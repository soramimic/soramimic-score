"""Convert local ONNX GAME files or a cached ReazonSpeech model for browser use."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

MODEL = "reazon-research/japanese-wav2vec2-base-rs35kh"


def quantize(source, target):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(source, target, op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)


def export_kana(directory, target):
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, local_files_only=True, attn_implementation="eager")
    # Blank, followed by the kana code points used by the browser aligner.
    groups = {chr(i): [] for i in range(0x30A1, 0x30FD)}
    for token, index in processor.tokenizer.get_vocab().items():
        if len(token) == 1 and "ぁ" <= token <= "ゖ":
            token = chr(ord(token) + 96)
        if token in groups:
            groups[token].append(index)

    class KanaProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            indices = [[model.config.pad_token_id, -1]] + [(ids + [-1, -1])[:2] for ids in groups.values()]
            self.register_buffer("indices", torch.tensor(indices))

        def forward(self, audio):
            centered = audio - audio.mean(dim=-1, keepdim=True)
            values = centered / torch.sqrt((centered * centered).mean(dim=-1, keepdim=True) + 1e-7)
            logits = self.model(values).logits
            pairs = logits[:, :, self.indices.clamp_min(0)].masked_fill(self.indices < 0, -1e4)
            return pairs.logsumexp(-1).log_softmax(-1)

    raw = directory / "kana.onnx"
    torch.onnx.export(KanaProjection().eval(), torch.zeros(1, 192000), raw, input_names=["audio"],
                      output_names=["emissions"], opset_version=17, dynamo=False)
    quantize(raw, target)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory outside the repository")
    parser.add_argument("--game", type=Path, help="GAME 1.0.3 medium ONNX directory")
    parser.add_argument("--kana", action="store_true", help="Convert the cached Japanese model")
    args = parser.parse_args()
    if not args.game and not args.kana:
        parser.error("Choose --game, --kana or both")
    if args.output.exists():
        parser.error("Choose an unused output path")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        output = directory / "models"
        output.mkdir()
        if args.game:
            for module in ("encoder.onnx", "segmenter.onnx", "estimator.onnx"):
                quantize(args.game / module, output / module)
            shutil.copyfile(args.game / "bd2dur.onnx", output / "bd2dur.onnx")
        if args.kana:
            export_kana(directory, output / "kana-q8.onnx")
        shutil.copytree(output, args.output)


if __name__ == "__main__":
    main()
