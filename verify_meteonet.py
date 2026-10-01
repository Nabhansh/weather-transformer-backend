import os
import torch

from app.inference.meteonet_model import (
    SpatiotemporalFusionTransformer
)


BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "models",
    "spatiotemporal_fusion_best.pt",
)


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def main():

    print("=" * 70)
    print("METEONET CHECKPOINT VERIFICATION")
    print("=" * 70)

    if not os.path.isfile(
        CHECKPOINT_PATH
    ):
        raise FileNotFoundError(
            CHECKPOINT_PATH
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    model = SpatiotemporalFusionTransformer(
        satellite_channels=4,
        arome_channels=4,
        hidden=64,
        temporal_heads=4,
        temporal_layers=2,
        temporal_ff=128,
        dropout=0.10,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    parameters = count_parameters(model)

    print("\n[1] CHECKPOINT")

    print("    Epoch      :", checkpoint["epoch"])
    print("    Val MAE    :", checkpoint["val_mae_c"])
    print("    Val RMSE   :", checkpoint["val_rmse_c"])
    print("    Residual μ :", checkpoint["residual_mean"])
    print("    Residual σ :", checkpoint["residual_std"])

    print("\n[2] MODEL")

    print(
        f"    Parameters : {parameters:,}"
    )

    assert parameters == 605_889

    print(
        "    Parameter contract: PASSED"
    )

    print("\n[3] FORWARD TEST")

    satellite = torch.randn(
        2,
        3,
        4,
        41,
        41,
        dtype=torch.float32,
    )

    arome = torch.randn(
        2,
        3,
        4,
        41,
        41,
        dtype=torch.float32,
    )

    with torch.no_grad():

        output, gate = model(
            satellite,
            arome,
            return_gate=True,
        )

    print(
        "    Satellite:",
        tuple(satellite.shape)
    )

    print(
        "    AROME    :",
        tuple(arome.shape)
    )

    print(
        "    Output   :",
        tuple(output.shape)
    )

    print(
        "    Gate     :",
        tuple(gate.shape)
    )

    assert output.shape == (
        2,
        1,
        41,
        41,
    )

    assert gate.shape == (
        2,
        64,
        41,
        41,
    )

    assert torch.isfinite(
        output
    ).all()

    assert torch.isfinite(
        gate
    ).all()

    print(
        "    Forward test: PASSED"
    )

    print("\n[4] GATE")

    print(
        f"    Min : {gate.min().item():.6f}"
    )

    print(
        f"    Max : {gate.max().item():.6f}"
    )

    print(
        f"    Mean: {gate.mean().item():.6f}"
    )

    assert gate.min().item() >= 0.0
    assert gate.max().item() <= 1.0

    print(
        "    Gate range: PASSED"
    )

    print("\n" + "=" * 70)
    print("METEONET CHECKPOINT VERIFICATION PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()