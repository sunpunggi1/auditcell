"""Stage 2 ExpressionDecoder (NumPy 참조 구현 + PyTorch 어댑터 + 부호 위반 감사)."""

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .prompts import parse_residual_genes


def load_safetensors_numpy(path: Path) -> Dict[str, np.ndarray]:
    """PyTorch/safetensors 의존성 없이 순수 NumPy로 safetensors 가중치 사전을 로드합니다."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"유효하지 않은 safetensors 파일입니다: {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "F64": np.float64,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
    }
    tensors: Dict[str, np.ndarray] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dt = meta["dtype"]
        start, end = meta["data_offsets"]
        buf = raw[data_start + start : data_start + end]
        shape = tuple(int(s) for s in meta["shape"])
        if dt == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        elif dt in dtype_map:
            arr = np.frombuffer(buf, dtype=dtype_map[dt]).reshape(shape).copy()
        else:
            raise ValueError(f"지원하지 않는 safetensors dtype입니다: {dt} ({key})")
        tensors[key] = arr
    return tensors


@dataclass
class ReconstructionResult:
    """Stage 2 디코더 복원 결과 및 부호 위반 진단 구조체."""

    pred_expr: np.ndarray
    pred_lfc: np.ndarray
    res_lfc: np.ndarray
    up: List[str]
    down: List[str]
    sign_violation_count: int
    max_sign_violation: float
    sign_violating_genes: List[Tuple[str, str, float]]


class NumpyExpressionDecoder:
    """CellGemma Stage 2 ExpressionDecoder의 순수 NumPy/float32 정밀 참조 구현.

    PyTorch/GPU가 없는 로컬 환경에서도 공식 디코더 수학(BatchNorm1d eval + Linear/ReLU MLP
    + 지수 하향 안전 공식)을 동일하게 검증하고 단위 테스트할 수 있도록 제공합니다.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        state_dict: Mapping[str, np.ndarray],
        max_exp_arg: float = 88.0,
        bn_eps: float = 1e-5,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.max_exp_arg = float(max_exp_arg)
        self.bn_eps = float(bn_eps)

        self.bn_weight = np.asarray(state_dict["bn0.weight"], dtype=np.float32)
        self.bn_bias = np.asarray(state_dict["bn0.bias"], dtype=np.float32)
        self.bn_mean = np.asarray(state_dict["bn0.running_mean"], dtype=np.float32)
        self.bn_var = np.asarray(state_dict["bn0.running_var"], dtype=np.float32)

        # mlp Sequential 구조: [0]=bn0, [1]=Linear, [2]=ReLU, [3]=Linear, [4]=ReLU, ..., [last]=Linear
        self.linears: List[Tuple[np.ndarray, np.ndarray]] = []
        idx = 1
        for _ in self.hidden_dims:
            w = np.asarray(state_dict[f"mlp.{idx}.weight"], dtype=np.float32)
            b = np.asarray(state_dict[f"mlp.{idx}.bias"], dtype=np.float32)
            self.linears.append((w, b))
            idx += 2
        w_out = np.asarray(state_dict[f"mlp.{idx}.weight"], dtype=np.float32)
        b_out = np.asarray(state_dict[f"mlp.{idx}.bias"], dtype=np.float32)
        self.linears.append((w_out, b_out))

    def predict(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
        """공식 ExpressionDecoder.forward()와 수학적으로 동일한 잔차 변화량을 계산합니다."""
        feats = np.asarray(features, dtype=np.float32)
        ctrl = np.asarray(control_expression, dtype=np.float32).reshape(-1, 1)
        if feats.ndim != 2 or feats.shape[1] != self.input_dim:
            raise ValueError(
                f"features 형상({feats.shape})이 input_dim={self.input_dim}과 맞지 않습니다."
            )
        if feats.shape[0] != ctrl.shape[0]:
            raise ValueError("features 행 수와 control_expression 길이가 일치해야 합니다.")

        h = np.concatenate([feats, ctrl], axis=1)
        # BatchNorm1d eval 모드
        h = (h - self.bn_mean) / np.sqrt(self.bn_var + self.bn_eps)
        h = h * self.bn_weight + self.bn_bias

        for layer_i, (w, b) in enumerate(self.linears):
            h = h @ w.T + b
            if layer_i < len(self.linears) - 1:
                h = np.maximum(0.0, h)

        x = h.astype(np.float32)
        eps = np.float32(1e-6)
        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            exp_term = np.minimum(x / ctrl_safe, np.float32(self.max_exp_arg))
            neg_delta = ctrl_safe * (np.exp(exp_term) - np.float32(1.0))
        out = np.where(x >= 0.0, x, neg_delta) + eps
        return out.reshape(-1).astype(np.float32)


def build_torch_expression_decoder(
    input_dim: int,
    hidden_dims: Sequence[int],
    max_exp_arg: float = 88.0,
) -> Any:
    """Colab/GPU 환경에서 safetensors 가중치를 로드할 공식 PyTorch ExpressionDecoder를 생성합니다."""
    import torch
    from torch import nn

    class TorchExpressionDecoder(nn.Module):
        def __init__(self, in_dim: int, h_dims: Sequence[int], max_exp_arg: float = 88.0):
            super().__init__()
            self.input_dim = int(in_dim)
            self.max_exp_arg = float(max_exp_arg)
            self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
            layers: List[nn.Module] = [self.bn0]
            d = self.input_dim + 1
            for h in h_dims:
                layers += [nn.Linear(d, int(h)), nn.ReLU()]
                d = int(h)
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
            eps = 1e-6
            ctrl = control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x >= 0, x, neg_delta) + eps

        def predict(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                out = self.forward(
                    torch.tensor(features, dtype=torch.float32),
                    torch.tensor(control_expression, dtype=torch.float32),
                )
            return out.squeeze(-1).detach().cpu().numpy().astype(np.float32)

    return TorchExpressionDecoder(input_dim, hidden_dims, max_exp_arg=max_exp_arg)


def build_task_onehot(input_dim: int) -> List[float]:
    """디코더 input_dim에서 task one-hot 벡터를 동적으로 생성합니다(input_dim=12 -> 0x7 + 1)."""
    task_dim = int(input_dim) - 4
    if task_dim < 0:
        raise ValueError(f"input_dim({input_dim})은 최소 4 이상이어야 합니다.")
    if task_dim == 0:
        return []
    return [0.0] * (task_dim - 1) + [1.0]


def _invoke_decoder(decoder: Any, feats: np.ndarray, ctrl_vals: np.ndarray) -> np.ndarray:
    """NumPy/PyTorch 디코더 또는 호출 가능 객체를 일관되게 실행합니다."""
    if hasattr(decoder, "predict"):
        return np.asarray(decoder.predict(feats, ctrl_vals), dtype=np.float32).reshape(-1)
    # 순수 PyTorch nn.Module이 직접 전달된 경우 지원
    import torch
    with torch.no_grad():
        out = decoder(
            torch.tensor(feats, dtype=torch.float32),
            torch.tensor(ctrl_vals, dtype=torch.float32),
        )
    return out.squeeze(-1).detach().cpu().numpy().astype(np.float32)


def reconstruct_expression(
    text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: Any,
    input_dim: Optional[int] = None,
    clamp_sign: bool = False,
    sign_tol: float = 1e-6,
) -> ReconstructionResult:
    """모델 출력 유전자 토큰을 Stage 2 ExpressionDecoder로 연속 발현량으로 복원합니다.

    - 기본값 `clamp_sign=False`: 공식 CellGemma 디코더 동작을 그대로 재현하고 부호 위반만 기록합니다.
    - `clamp_sign=True`: V1에서 발견된 저순위 부호 반전 버그 완화 민감도 분석용입니다.
    """
    genes_up = [str(g).upper() for g in genes]
    gene_to_idx = {g: i for i, g in enumerate(genes_up)}
    up, down = parse_residual_genes(text, gene_to_idx)

    ctrl_arr = np.asarray(ctrl_expr, dtype=np.float32)
    base_arr = np.asarray(baseline, dtype=np.float32)
    residual_raw = np.zeros_like(base_arr, dtype=np.float32)

    sign_violation_count = 0
    max_sign_violation = 0.0
    sign_violating_genes: List[Tuple[str, str, float]] = []

    if up or down:
        in_dim = int(input_dim if input_dim is not None else getattr(decoder, "input_dim", 12))
        task_oh = build_task_onehot(in_dim)
        feats: List[List[float]] = []
        ctrl_vals: List[float] = []
        meta_rows: List[Tuple[int, str, float]] = []

        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(base_arr[idx]))
                meta_rows.append((idx, g, is_up))

        deltas = _invoke_decoder(
            decoder,
            np.asarray(feats, dtype=np.float32),
            np.asarray(ctrl_vals, dtype=np.float32),
        )

        for (idx, g, is_up), raw_d in zip(meta_rows, deltas):
            d = float(raw_d)
            if is_up > 0.5 and d < -sign_tol:
                sign_violation_count += 1
                max_sign_violation = max(max_sign_violation, abs(d))
                sign_violating_genes.append((g, "+", d))
                if clamp_sign:
                    d = 0.0
            elif is_up < 0.5 and d > sign_tol:
                sign_violation_count += 1
                max_sign_violation = max(max_sign_violation, abs(d))
                sign_violating_genes.append((g, "-", d))
                if clamp_sign:
                    d = 0.0
            residual_raw[idx] = np.float32(d)

    pred_expr = np.maximum(np.float32(0.0), base_arr + residual_raw)
    pred_lfc = pred_expr - ctrl_arr
    res_lfc = pred_expr - base_arr
    return ReconstructionResult(
        pred_expr=pred_expr,
        pred_lfc=pred_lfc,
        res_lfc=res_lfc,
        up=up,
        down=down,
        sign_violation_count=sign_violation_count,
        max_sign_violation=float(max_sign_violation),
        sign_violating_genes=sign_violating_genes,
    )
