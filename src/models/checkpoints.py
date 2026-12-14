"""Load a frozen model only after checking the experiment identity."""
import torch


def load_model(model, path, *, seed, split, mode=None, scale_kind=None):
    """Load CPU weights. Early fusion checkpoints implicitly used quadratic scaling."""
    pack = torch.load(path, weights_only=True, map_location="cpu")
    expected = {"seed": seed, "split": split}
    if mode is not None:
        expected["mode"] = mode
    if scale_kind is not None:
        expected["scale_kind"] = scale_kind
    for key, value in expected.items():
        actual = pack.get(key, "quadratic" if key == "scale_kind" else None)
        if actual != value:
            raise ValueError(f"{path}: expected {key}={value!r}, got {actual!r}")
    model.load_state_dict(pack["state"], strict=True)
    return model.eval()
