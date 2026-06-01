from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from common.models.scaler import StandardScaler
from graph_physics.data.features import build_condition_matrix, build_param_matrix
from graph_physics.data.loader import OBJECTIVE_FIELDS, TARGET_FIELDS
from graph_physics.gnn.attention import (
    ParamAttention,
    ParamAttentionConfig,
    StructuralAttention,
    StructuralAttentionConfig,
)
from graph_physics.gnn.encoder import GraphEncoder, GraphEncoderConfig
from graph_physics.gnn.surrogate_model import SurrogateHeadConfig, SurrogatePredictor, SurrogateModel
from graph_physics.graph.pb_hypergraph import build_guidance_graphs, build_vocab
from graph_physics.utils.struct_features import build_struct_feature_batch, build_struct_feature_map


def _select_targets(target_mode: str) -> List[str]:
    if target_mode == "global":
        return list(OBJECTIVE_FIELDS)
    return list(TARGET_FIELDS)


def _select_device(requested: str) -> torch.device:
    req = (requested or "auto").lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


def _build_node_features(graph, feat_dim: int, device: torch.device) -> torch.Tensor:
    if feat_dim <= 0:
        return torch.zeros((len(graph.node_idx), 0), dtype=torch.float32, device=device)
    return torch.zeros((len(graph.node_idx), feat_dim), dtype=torch.float32, device=device)


def _build_unique_mapping(names: List[str], params_scaled: np.ndarray) -> Tuple[List[str], np.ndarray, np.ndarray]:
    key_to_index: Dict[Tuple[str, Tuple[float, ...]], int] = {}
    unique_names: List[str] = []
    unique_params: List[np.ndarray] = []
    inverse = np.zeros(len(names), dtype=int)
    for row_idx, name in enumerate(names):
        param_key = tuple(float(v) for v in np.round(params_scaled[row_idx], 12))
        key = (str(name), param_key)
        unique_idx = key_to_index.get(key)
        if unique_idx is None:
            unique_idx = len(unique_names)
            key_to_index[key] = unique_idx
            unique_names.append(str(name))
            unique_params.append(np.array(param_key, dtype=float))
        inverse[row_idx] = unique_idx
    if not unique_params:
        return unique_names, np.zeros((0, params_scaled.shape[1]), dtype=float), inverse
    return unique_names, np.stack(unique_params, axis=0), inverse


def _encode_unique(
    gnn: GraphEncoder,
    guidance_graphs: Dict[str, object],
    unique_names: List[str],
    unique_params_scaled: np.ndarray,
) -> torch.Tensor:
    device = next(gnn.parameters()).device
    emb_unique = torch.zeros((len(unique_names), gnn.config.embed_dim), dtype=torch.float32, device=device)
    for unique_idx, name in enumerate(unique_names):
        graph = guidance_graphs.get(str(name))
        if graph is None:
            continue
        feat = _build_node_features(graph, gnn.config.feat_dim, device)
        phys_params = torch.tensor(unique_params_scaled[unique_idx], dtype=torch.float32, device=device)
        emb_unique[unique_idx] = gnn.forward(graph, node_features=feat, phys_params=phys_params)
    return emb_unique


def _apply_attention_torch(
    embeddings: torch.Tensor,
    attention_mode: str,
    structural_attention: StructuralAttention,
    param_attention: ParamAttention,
    struct_features: np.ndarray,
    param_features: np.ndarray,
) -> torch.Tensor:
    if embeddings.numel() == 0:
        return embeddings
    out = embeddings
    if attention_mode in {"struct", "dual"} and structural_attention is not None and struct_features is not None:
        feat_t = torch.tensor(struct_features, dtype=torch.float32, device=embeddings.device)
        out, _ = structural_attention.apply_torch(out, feat_t)
    if attention_mode in {"param", "dual"} and param_attention is not None and param_features is not None:
        feat_t = torch.tensor(param_features, dtype=torch.float32, device=embeddings.device)
        out, _ = param_attention.apply_torch(out, feat_t)
    return out


def _prepare_split(
    names_all: np.ndarray,
    params_scaled: np.ndarray,
    indices: np.ndarray,
    att_mode: str,
    struct_map: Dict[str, np.ndarray],
    struct_dim: int,
    device: torch.device,
) -> Dict[str, object]:
    split_idx = indices if len(indices) else np.arange(len(names_all))
    split_names = [str(names_all[idx]) for idx in split_idx]
    unique_names, unique_params_scaled, inverse = _build_unique_mapping(split_names, params_scaled[split_idx])
    struct_features = None
    if att_mode in {"struct", "dual"}:
        struct_features = build_struct_feature_batch(unique_names, struct_map, struct_dim)
    return {
        "indices": split_idx,
        "unique_names": unique_names,
        "unique_params_scaled": unique_params_scaled,
        "inverse_t": torch.as_tensor(inverse, dtype=torch.long, device=device),
        "param_features": unique_params_scaled,
        "struct_features": struct_features,
    }


def train_surrogate(
    data: Dict[str, np.ndarray],
    guidance_exprs: Dict[str, List[str]],
    out_model: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    target_log: bool,
    gnn_embed_dim: int,
    gnn_layers: int,
    gnn_learning_rate: float,
    gnn_weight_decay: float,
    gnn_grad_clip: float,
    val_split: float,
    target_mode: str,
    att_alpha: float,
    att_sigma: float,
    att_mode: str,
    att_struct_dim: int,
    att_path_depth: int,
    att_subtree_depth: int,
    cond_embed_dim: int,
    head_hidden: int,
    device: str = "auto",
) -> None:
    del batch_size
    expressions = [expr for exprs in guidance_exprs.values() for expr in exprs]
    vocab = build_vocab(expressions)
    guidance_graphs = build_guidance_graphs(guidance_exprs, vocab)

    params = build_param_matrix(data)
    att_mode = (att_mode or "dual").lower()
    if att_mode not in {"struct", "param", "dual"}:
        raise ValueError(f"Unsupported attention mode: {att_mode}")
    struct_dim = int(max(8, att_struct_dim))
    struct_map = None
    structural_attention = None
    param_attention = None
    if att_mode in {"struct", "dual"}:
        struct_map = build_struct_feature_map(
            guidance_exprs,
            dim=struct_dim,
            subtree_depth=int(att_subtree_depth),
            path_depth=int(att_path_depth),
        )
        structural_attention = StructuralAttention(
            StructuralAttentionConfig(alpha=float(att_alpha), temperature=float(att_sigma))
        )
    if att_mode in {"param", "dual"}:
        param_attention = ParamAttention(ParamAttentionConfig(alpha=float(att_alpha), sigma=float(att_sigma)))

    cond_parts = [build_condition_matrix(data), params]
    if att_mode in {"struct", "dual"}:
        row_struct = build_struct_feature_batch([str(name) for name in data["control_law_id"]], struct_map, struct_dim)
        cond_parts.append(row_struct)
    cond = np.hstack(cond_parts)
    cond_scaler = StandardScaler().fit(cond)
    cond_scaled = cond_scaler.transform(cond)

    param_scaler = StandardScaler().fit(params)
    params_scaled = param_scaler.transform(params)

    target_names = _select_targets(target_mode)
    y = np.stack([data[name] for name in target_names], axis=1)
    if target_log and target_mode != "global":
        print("target_log disabled for full targets (accel/corr may be negative).")
        target_log = False
    if target_log:
        y = np.log1p(np.maximum(y, 0.0))
    target_scaler = StandardScaler().fit(y)
    y_scaled = target_scaler.transform(y)

    n = y_scaled.shape[0]
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    split = int(n * (1 - val_split))
    train_idx = indices[:split]
    val_idx = indices[split:]

    gnn_cfg = GraphEncoderConfig(
        embed_dim=int(gnn_embed_dim),
        num_layers=int(gnn_layers),
        feat_dim=0,
        unordered_attention=True,
        unordered_alpha=1.0,
        use_residual=True,
        use_layernorm=True,
        use_nt_injection=True,
    )
    gnn = GraphEncoder(vocab_size=len(vocab), config=gnn_cfg, seed=seed)

    head_cfg = SurrogateHeadConfig(
        cond_dim=cond_scaled.shape[1],
        cond_embed_dim=int(cond_embed_dim),
        head_hidden=int(head_hidden),
        out_dim=y_scaled.shape[1],
    )
    predictor = SurrogatePredictor(gnn, head_cfg)

    device_t = _select_device(device)
    gnn.to(device_t)
    predictor.to(device_t)

    gnn_params = list(gnn.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": list(predictor.cond_embed.parameters()) + list(predictor.head.parameters()), "lr": float(learning_rate)},
            {
                "params": gnn_params,
                "lr": float(gnn_learning_rate),
                "weight_decay": float(gnn_weight_decay),
            },
        ],
        weight_decay=float(weight_decay),
    )

    train_cond_t = torch.tensor(cond_scaled[train_idx], dtype=torch.float32, device=device_t)
    train_y_t = torch.tensor(y_scaled[train_idx], dtype=torch.float32, device=device_t)
    val_indices = val_idx if len(val_idx) else train_idx
    val_cond_t = torch.tensor(cond_scaled[val_indices], dtype=torch.float32, device=device_t)
    val_y_t = torch.tensor(y_scaled[val_indices], dtype=torch.float32, device=device_t)

    split_struct_map = struct_map if struct_map is not None else {}
    train_pack = _prepare_split(
        names_all=data["control_law_id"],
        params_scaled=params_scaled,
        indices=train_idx,
        att_mode=att_mode,
        struct_map=split_struct_map,
        struct_dim=struct_dim,
        device=device_t,
    )
    val_pack = _prepare_split(
        names_all=data["control_law_id"],
        params_scaled=params_scaled,
        indices=val_indices,
        att_mode=att_mode,
        struct_map=split_struct_map,
        struct_dim=struct_dim,
        device=device_t,
    )

    best_val = float("inf")
    best_state = None
    patience = 50
    wait = 0

    for epoch in range(int(epochs)):
        gnn.train()
        predictor.train()
        optimizer.zero_grad()

        emb_unique_train = _encode_unique(
            gnn,
            guidance_graphs,
            train_pack["unique_names"],
            train_pack["unique_params_scaled"],
        )
        emb_unique_train = _apply_attention_torch(
            emb_unique_train,
            att_mode,
            structural_attention,
            param_attention,
            train_pack["struct_features"],
            train_pack["param_features"],
        )
        emb_train = emb_unique_train.index_select(0, train_pack["inverse_t"])
        pred_train = predictor(emb_train, train_cond_t)
        loss = F.mse_loss(pred_train, train_y_t)
        loss.backward()
        if float(gnn_grad_clip) > 0:
            torch.nn.utils.clip_grad_norm_(gnn_params, float(gnn_grad_clip))
        optimizer.step()
        train_mse = float(loss.item())

        gnn.eval()
        predictor.eval()
        with torch.no_grad():
            emb_unique_val = _encode_unique(
                gnn,
                guidance_graphs,
                val_pack["unique_names"],
                val_pack["unique_params_scaled"],
            )
            emb_unique_val = _apply_attention_torch(
                emb_unique_val,
                att_mode,
                structural_attention,
                param_attention,
                val_pack["struct_features"],
                val_pack["param_features"],
            )
            emb_val = emb_unique_val.index_select(0, val_pack["inverse_t"])
            pred_val = predictor(emb_val, val_cond_t)
            val_mse = float(F.mse_loss(pred_val, val_y_t).item())
        print(f"Epoch {epoch+1}/{epochs} | train_mse={train_mse:.6g} | val_mse={val_mse:.6g}")

        if val_mse < best_val:
            best_val = val_mse
            best_state = {
                "gnn": {k: v.detach().cpu().clone() for k, v in gnn.state_dict().items()},
                "head": {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()},
            }
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping.")
                break

    if best_state is not None:
        gnn.load_state_dict(best_state["gnn"])
        predictor.load_state_dict(best_state["head"])

    attention_cfg = StructuralAttentionConfig(alpha=float(att_alpha), temperature=float(att_sigma))
    if att_mode == "param":
        attention_cfg = ParamAttentionConfig(alpha=float(att_alpha), sigma=float(att_sigma))
    model = SurrogateModel(
        gnn=gnn,
        head=predictor,
        cond_scaler=cond_scaler,
        param_scaler=param_scaler,
        target_scaler=target_scaler,
        target_log=bool(target_log),
        target_names=target_names,
        vocab=vocab,
        attention_mode=att_mode,
        attention_alpha=attention_cfg.alpha,
        attention_sigma=attention_cfg.sigma if hasattr(attention_cfg, "sigma") else attention_cfg.temperature,
        struct_dim=int(max(0, att_struct_dim)),
        struct_path_depth=int(att_path_depth),
        struct_subtree_depth=int(att_subtree_depth),
    )
    out_path = Path(out_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"Saved surrogate model to {out_path}")
