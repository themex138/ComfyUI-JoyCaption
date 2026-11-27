import ast
import contextlib
import inspect
import io
from pathlib import Path
import types
import unittest
from unittest.mock import Mock

from jinja2.sandbox import ImmutableSandboxedEnvironment


SOURCE = Path(__file__).resolve().parents[1] / "JC_GGUF.py"


def load_node_logic():
    # Exercise the real node methods without importing ComfyUI or loading models.
    names = {
        "JoyCaptionChatHandler", "ModelLoadError", "suppress_output",
        "build_prompt", "JC_GGUF_Models", "JC_GGUF",
    }
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    namespace = {
        "Llava15ChatHandler": object,
        "Path": Path,
        "Image": types.SimpleNamespace(Image=object, Resampling=types.SimpleNamespace(BILINEAR=2)),
        "gc": types.SimpleNamespace(collect=Mock()),
        "torch": types.SimpleNamespace(inference_mode=contextlib.nullcontext, cuda=types.SimpleNamespace(empty_cache=Mock())),
        "ToPILImage": lambda: lambda tensor: "MEDIA_SENTINEL",
        "GGUF_MODELS": {"JoyCaption Beta One (Q2_K)": {"name": "MODEL_SENTINEL"}},
        "CAPTION_TYPE_MAP": {"Descriptive": ["ANY {name}", "COUNT {word_count}", "LENGTH {length} {name}"]},
        "CAPTION_LENGTH_CHOICES": ["any", "short"],
        "MODEL_SETTINGS": {
            "default_system_prompt": "SYSTEM_SENTINEL", "default_max_tokens": 64,
            "default_temperature": 0.6, "default_top_p": 0.9, "default_top_k": 0,
        },
        "GGUF_SETTINGS": {"default_image_size": (336, 336)},
        "_MODEL_CACHE": {},
    }
    exec(compile(tree, str(SOURCE), "exec"), namespace)
    return namespace


class GGUFTests(unittest.TestCase):
    def test_import_preserves_torch_backend_and_allocator_settings(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        # Run module-level torch/env configuration without imports or model setup.
        tree.body = [node for node in tree.body
                     if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr, ast.If))
                     and any(isinstance(child, ast.Name) and child.id in ("torch", "os")
                             for child in ast.walk(node))]
        for flag in (False, True):
            for allocator in ({}, {"PYTORCH_CUDA_ALLOC_CONF": "USER_SETTING_SENTINEL"}):
                with self.subTest(flag=flag, allocator_set=bool(allocator)):
                    backends = types.SimpleNamespace(
                        cudnn=types.SimpleNamespace(benchmark=flag),
                        cuda=types.SimpleNamespace(
                            matmul=types.SimpleNamespace(allow_tf32=flag), allow_tf32=flag),
                    )
                    environment = dict(allocator)
                    exec(compile(tree, str(SOURCE), "exec"), {
                        "torch": types.SimpleNamespace(
                            cuda=types.SimpleNamespace(is_available=lambda: True), backends=backends),
                        "os": types.SimpleNamespace(environ=environment),
                    })
                    self.assertEqual(backends.cudnn.benchmark, flag)
                    self.assertEqual(backends.cuda.matmul.allow_tf32, flag)
                    self.assertEqual(backends.cuda.allow_tf32, flag)
                    self.assertEqual(
                        {key: value for key, value in environment.items() if key.startswith("PYTORCH_")},
                        allocator,
                    )

    def setUp(self):
        self.logic = load_node_logic()
        self.node_class = self.logic["JC_GGUF"]
        self.model_class = self.logic["JC_GGUF_Models"]
        self.predictor = Mock()
        self.predictor.generate.return_value = "CAPTION_SENTINEL"
        self.logic["JC_GGUF_Models"] = Mock(return_value=self.predictor)

    def generate(self, **kwargs):
        node = self.node_class()
        with contextlib.redirect_stdout(io.StringIO()):
            result = node.generate(
                [Mock()], "JoyCaption Beta One (Q2_K)", "GPU", "Descriptive", "short",
                "Clear After Run", **kwargs,
            )
        self.assertEqual(result, ("CAPTION_SENTINEL",))
        self.assertIsNone(node.predictor)
        self.logic["torch"].cuda.empty_cache.assert_called_once()
        return self.predictor.generate.call_args.kwargs["prompt"]

    def test_custom_prompt_is_optional_for_old_workflows(self):
        inputs = self.node_class.INPUT_TYPES()
        self.assertNotIn("custom_prompt", inputs["required"])
        self.assertEqual(inputs["optional"]["custom_prompt"][1]["default"], "")
        parameters = inspect.signature(self.node_class.generate).parameters
        self.assertEqual(parameters["custom_prompt"].default, "")
        self.assertEqual(list(parameters)[-2:], ["extra_options", "custom_prompt"])
        self.assertEqual(self.generate(), "LENGTH short {NAME}")

    def test_custom_prompt_overrides_style_and_options(self):
        self.assertEqual(
            self.generate(custom_prompt="CUSTOM\nREQUEST", extra_options=(["EXTRA"], "NAME_SENTINEL")),
            "CUSTOM\nREQUEST",
        )

    def test_whitespace_prompt_keeps_style_and_options(self):
        self.assertEqual(
            self.generate(custom_prompt=" \n\t", extra_options=(["EXTRA"], "NAME_SENTINEL")),
            "LENGTH short NAME_SENTINEL EXTRA",
        )

    def test_llama3_template_preserves_system_and_media(self):
        handler = self.logic["JoyCaptionChatHandler"]
        template = ImmutableSandboxedEnvironment().from_string(handler.CHAT_FORMAT)
        for url in ("MEDIA_SENTINEL", {"url": "MEDIA_SENTINEL"}):
            with self.subTest(url_type=type(url).__name__):
                rendered = template.render(messages=[
                    {"role": "system", "content": "SYSTEM_SENTINEL"},
                    {"role": "user", "content": [
                        {"type": "text", "text": "REQUEST_SENTINEL"},
                        {"type": "image_url", "image_url": url},
                    ]},
                ], add_generation_prompt=True)
                self.assertEqual(rendered,
                    "<|start_header_id|>system<|end_header_id|>\n\nSYSTEM_SENTINEL<|eot_id|>"
                    "<|start_header_id|>user<|end_header_id|>\n\nMEDIA_SENTINELREQUEST_SENTINEL<|eot_id|>"
                    "<|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_completion_stops_at_turn_boundaries(self):
        predictor = self.model_class.__new__(self.model_class)
        predictor._create_completion = Mock(return_value={"choices": [{"message": {"content": " CAPTION_SENTINEL "}}]})
        media = Mock(mode="RGB")
        media.resize.return_value = media
        result = predictor.generate(media, "SYSTEM_SENTINEL", "REQUEST_SENTINEL", 64, 0.6, 0.9, 0)
        self.assertEqual(result, "CAPTION_SENTINEL")
        self.assertEqual(predictor._create_completion.call_args.args[0]["stop"],
                         ["<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>"])


if __name__ == "__main__":
    unittest.main()
