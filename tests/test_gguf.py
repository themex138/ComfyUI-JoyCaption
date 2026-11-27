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
        "build_prompt", "JC_GGUF_Models", "JC_GGUF", "JC_GGUF_adv",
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
        self.predictor.model = object()
        self.predictor.close.side_effect = lambda: setattr(self.predictor, "model", None)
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
        self.predictor.close.assert_called_once()
        self.logic["gc"].collect.assert_called_once()
        return self.predictor.generate.call_args.kwargs["prompt"]

    def call_node(self, node, memory_management="Clear After Run", **overrides):
        arguments = dict(
            image=[Mock()], model="JoyCaption Beta One (Q2_K)", processing_mode="GPU",
            prompt_style="Descriptive", caption_length="short", memory_management=memory_management,
        )
        if isinstance(node, self.logic["JC_GGUF_adv"]):
            arguments.update(max_new_tokens=64, temperature=0.6, top_p=0.9, top_k=0, custom_prompt="")
        arguments.update(overrides)
        with contextlib.redirect_stdout(io.StringIO()):
            return node.generate(**arguments)

    def test_both_nodes_raise_loading_failures(self):
        self.logic["JC_GGUF_Models"].side_effect = RuntimeError("LOAD_FAILURE_SENTINEL")
        for name in ("JC_GGUF", "JC_GGUF_adv"):
            with self.subTest(node=name), self.assertRaisesRegex(RuntimeError, "LOAD_FAILURE_SENTINEL"):
                self.call_node(self.logic[name]())

    def test_both_nodes_release_model_when_generation_fails(self):
        self.predictor.generate.side_effect = RuntimeError("GENERATION_FAILURE_SENTINEL")
        for name in ("JC_GGUF", "JC_GGUF_adv"):
            with self.subTest(node=name):
                self.predictor.model = object()
                self.predictor.close.reset_mock()
                node = self.logic[name]()
                with self.assertRaisesRegex(RuntimeError, "GENERATION_FAILURE_SENTINEL"):
                    self.call_node(node)
                self.assertIsNone(node.predictor)
                self.predictor.close.assert_called_once()

    def test_global_to_clear_reuses_then_closes_model_in_both_nodes(self):
        for name in ("JC_GGUF", "JC_GGUF_adv"):
            with self.subTest(node=name):
                self.setUp()
                node = self.logic[name]()
                self.call_node(node, "Global Cache")
                self.assertEqual(len(self.logic["_MODEL_CACHE"]), 1)
                self.predictor.close.assert_not_called()
                self.call_node(node)
                self.logic["JC_GGUF_Models"].assert_called_once()
                self.predictor.close.assert_called_once()
                self.logic["gc"].collect.assert_called_once()
                self.assertEqual(self.logic["_MODEL_CACHE"], {})
                self.assertIsNone(node.predictor)

    def test_other_node_can_clear_shared_model_and_original_node_reloads(self):
        cached_node = self.node_class()
        self.call_node(cached_node, "Global Cache")
        self.call_node(self.logic["JC_GGUF_adv"]())
        self.predictor.close.assert_called_once()
        self.assertIsNone(self.predictor.model)
        self.assertEqual(self.logic["_MODEL_CACHE"], {})
        replacement = Mock(model=object())
        replacement.generate.return_value = "CAPTION_SENTINEL"
        self.logic["JC_GGUF_Models"].return_value = replacement
        self.call_node(cached_node, "Global Cache")
        self.assertEqual(self.logic["JC_GGUF_Models"].call_count, 2)
        self.assertIs(cached_node.predictor, replacement)

    def test_keep_and_global_share_existing_model_without_extra_loads(self):
        node = self.node_class()
        for memory in ("Keep in Memory", "Keep in Memory", "Global Cache", "Keep in Memory"):
            self.call_node(node, memory)
        self.logic["JC_GGUF_Models"].assert_called_once()
        self.predictor.close.assert_not_called()
        self.logic["gc"].collect.assert_not_called()
        self.call_node(node)
        self.predictor.close.assert_called_once()

    def test_switching_model_releases_previous_cache_before_loading(self):
        self.logic["GGUF_MODELS"]["Alternate"] = {"name": "ALTERNATE_MODEL_SENTINEL"}
        node = self.node_class()
        self.call_node(node, "Global Cache")
        replacement = Mock(model=object())
        replacement.generate.return_value = "CAPTION_SENTINEL"

        def load_replacement(*args):
            self.assertIsNone(self.predictor.model)
            self.assertEqual(self.logic["_MODEL_CACHE"], {})
            return replacement

        self.logic["JC_GGUF_Models"].side_effect = load_replacement
        self.call_node(node, "Global Cache", model="Alternate")
        self.predictor.close.assert_called_once()
        self.assertIs(node.predictor, replacement)

    def test_both_nodes_release_model_when_preprocessing_fails(self):
        self.logic["ToPILImage"] = Mock(side_effect=RuntimeError("MEDIA_FAILURE_SENTINEL"))
        for name in ("JC_GGUF", "JC_GGUF_adv"):
            with self.subTest(node=name):
                self.predictor.model = object()
                self.predictor.close.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "MEDIA_FAILURE_SENTINEL"):
                    self.call_node(self.logic[name]())
                self.predictor.close.assert_called_once()

    def test_model_wrapper_close_is_idempotent(self):
        predictor = self.model_class.__new__(self.model_class)
        native = Mock()
        predictor.model = native
        predictor.close()
        predictor.close()
        native.close.assert_called_once()
        self.assertIsNone(predictor.model)

    def test_completion_error_propagates_instead_of_becoming_caption_text(self):
        predictor = self.model_class.__new__(self.model_class)
        predictor._create_completion = Mock(side_effect=RuntimeError("COMPLETION_FAILURE_SENTINEL"))
        media = Mock(mode="RGB")
        media.resize.return_value = media
        with self.assertRaisesRegex(RuntimeError, "COMPLETION_FAILURE_SENTINEL"):
            predictor.generate(media, "SYSTEM_SENTINEL", "REQUEST_SENTINEL", 64, 0.6, 0.9, 0)

    def test_successful_clear_collects_once_after_native_close(self):
        predictor = self.model_class.__new__(self.model_class)
        predictor.model = Mock()
        native = predictor.model
        predictor._create_completion = Mock(return_value={"choices": [{"message": {"content": "CAPTION_SENTINEL"}}]})
        media = Mock(mode="RGB")
        media.resize.return_value = media
        self.logic["ToPILImage"] = lambda: lambda tensor: media
        self.logic["JC_GGUF_Models"].return_value = predictor
        self.logic["gc"].collect.side_effect = lambda: self.assertIsNone(predictor.model)
        self.call_node(self.node_class())
        native.close.assert_called_once()
        self.logic["gc"].collect.assert_called_once()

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
