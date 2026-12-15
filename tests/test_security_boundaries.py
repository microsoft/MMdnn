import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request
import zipfile

import numpy as np

from mmdnn.conversion._script import convert, convertToIR, dump_code, extractModel, IRToCode
from mmdnn.conversion.common.DataStructure.emitter import Emitter
from mmdnn.conversion.common.DataStructure.parser import Parser
from mmdnn.conversion.common.IR.graph_pb2 import GraphDef
from mmdnn.conversion.common.IR.IR_graph import IRGraph
from mmdnn.conversion.common.model_loading import load_pytorch_model
from mmdnn.conversion.common.utils import download_verified_file
from mmdnn.conversion.common.weights import save_weights


class ModelSecurityTest(unittest.TestCase):
    def test_ir_accepts_scoped_names_and_rejects_non_tokens(self):
        graph = GraphDef()
        graph.node.add(name='model/input', op='DataInput')
        output = graph.node.add(name='model/block-1[0]', op='Relu', input=['model/input:0'])
        output.attr['scope'].s = b'model/block_1'
        output.attr['data_format'].s = b'NHWC'

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pb'
            path.write_bytes(graph.SerializeToString())
            ir = IRGraph(path)
            ir.build(emitting_python=True)
            self.assertEqual(ir.output_layers, ['model/block-1[0]'])

            for name, edge, scope, token, message in (
                ("layer'name", 'model/input:0', b'model/block_1', b'NHWC', 'node name'),
                ('layer', 'model/input:output', b'model/block_1', b'NHWC', 'input reference'),
                ('layer', 'model/input:0', b'model/block 1', b'NHWC', 'scope'),
                ('layer', 'model/input:0', b'model/block_1', b'not a token', 'attribute'),
            ):
                with self.subTest(message=message):
                    output.name = name
                    output.input[0] = edge
                    output.attr['scope'].s = scope
                    output.attr['data_format'].s = token
                    path.write_bytes(graph.SerializeToString())
                    with self.assertRaisesRegex(ValueError, message):
                        IRGraph(path).build(emitting_python=True)

    def test_python_codegen_rejects_invalid_and_colliding_identifiers(self):
        graph = GraphDef()
        graph.node.add(name='model/input', op='DataInput')
        output = graph.node.add(name='model_input', op='Relu', input=['model/input'])

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pb'
            for name, message in (
                ('model_input', 'Conflicting Python identifier'),
                ('class', 'does not map to a Python identifier'),
                ('3x3/relu', 'does not map to a Python identifier'),
                ('resnet.v1/relu', 'does not map to a Python identifier'),
            ):
                with self.subTest(name=name):
                    output.name = name
                    path.write_bytes(graph.SerializeToString())
                    with self.assertRaisesRegex(ValueError, message):
                        IRGraph(path).build(emitting_python=True)

    def test_command_line_does_not_trust_legacy_models_implicitly(self):
        for framework in ('pytorch', 'keras', 'torch7'):
            with self.subTest(framework=framework):
                args = convertToIR._get_parser().parse_args(['-f', framework, '-d', 'out'])
                with self.assertRaisesRegex(ValueError, '--trust-model'):
                    convertToIR._convert(args)

        args, remaining = convert._get_parser().parse_known_args(
            ['-sf', 'keras', '-iw', 'model.h5', '-df', 'onnx', '-om', 'out.onnx', '--trust-model'])
        ir_args, _ = convert._extract_ir_args(args, remaining, 'out')
        self.assertTrue(ir_args.trust_model)

    def test_ir_generation_preserves_names_as_tensorflow_data(self):
        graph = GraphDef()
        source = graph.node.add(name='model/input', op='DataInput')
        for size in (-1, 4):
            source.attr['shape'].shape.dim.add(size=size)
        graph.node.add(name='model/relu', op='Relu', input=['model/input'])

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pb'
            output = Path(directory) / 'model.py'
            path.write_bytes(graph.SerializeToString())
            args = IRToCode._get_parser().parse_args(['-f', 'tensorflow', '-n', str(path), '-o', str(output)])
            self.assertEqual(IRToCode._convert(args), 0)
            script = output.read_text(encoding='utf-8')
            self.assertIn("name = 'model/input'", script)
            compile(script, str(output), 'exec')

    def test_pytorch_loader_only_deserializes_trusted_files(self):
        model_type = type('TestModel', (), {})
        model = model_type()
        calls = []

        def deserialize(path, map_location=None, *, weights_only=True):
            calls.append((path, map_location, weights_only))
            return model

        fake_torch = SimpleNamespace(load=deserialize, nn=SimpleNamespace(Module=model_type))
        with patch.dict(sys.modules, torch=fake_torch):
            with self.assertRaisesRegex(ValueError, '--trust-model'):
                load_pytorch_model('model.pth')
            self.assertEqual(calls, [])
            self.assertIs(load_pytorch_model('model.pth', trust_model=True), model)
        self.assertEqual(calls, [('model.pth', 'cpu', False)])

    def test_dump_only_imports_explicitly_trusted_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'network.py'
            path.write_text('MODEL_LABEL = "sample"\n', encoding='utf-8')
            saver = Mock()
            with patch.object(dump_code, 'import_module', return_value=SimpleNamespace(save_model=saver)) as resolve:
                with self.assertRaisesRegex(ValueError, '--trust-network-code'):
                    dump_code.dump_code('keras', path, 'weights.npy', 'model.h5', None)
                resolve.assert_not_called()
                before = sys.path[:]
                result = dump_code.dump_code('keras', path, 'weights.npy', 'model.h5', None,
                                             trust_network_code=True)
            self.assertEqual(result, 0)
            self.assertEqual(saver.call_args[0][0].MODEL_LABEL, 'sample')
            self.assertEqual(sys.path, before)


class WeightArchiveTest(unittest.TestCase):
    def test_mxnet_emits_a_string_literal_for_pathlike_weights(self):
        graph = GraphDef()
        source = graph.node.add(name='model/input', op='DataInput')
        for size in (-1, 4, 4, 3):
            source.attr['shape'].shape.dim.add(size=size)
        graph.node.add(name='model/relu', op='Relu', input=['model/input'])

        with TemporaryDirectory() as directory, patch.dict(sys.modules, mxnet=SimpleNamespace()):
            from mmdnn.conversion.mxnet.mxnet_emitter import MXNetEmitter
            directory = Path(directory)
            network = directory / 'model.pb'
            weights = directory / 'input.npy'
            target_weights = directory / "model's weights.npy"
            network.write_bytes(graph.SerializeToString())
            save_weights({}, weights)
            code = MXNetEmitter((network, weights, target_weights)).gen_code('test')
            self.assertIn('deploy_weight(model, {!r})'.format(str(target_weights)), code)

    def test_parser_and_generated_loader_round_trip_weights(self):
        expected = np.arange(6, dtype=np.float32).reshape(2, 3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npy'
            parser = Parser()
            parser.weight_loaded = True
            parser.set_weight('scope/conv', 'weights', expected)
            parser.set_weight('scope/conv', 'metadata', (np.int64(7), ['tag']))
            parser.save_weights(path)

            emitter = Emitter()
            emitter._load_weights(path)
            namespace = {}
            exec(compile(emitter.weight_loader_code, 'generated_loader', 'exec'), namespace)
            for weights in (emitter.weights_dict, namespace['load_weights'](path)):
                entry = weights['scope/conv']
                np.testing.assert_array_equal(entry['weights'], expected)
                self.assertEqual(entry['weights'].dtype, np.dtype('float32'))
                self.assertEqual(entry['metadata'], (np.int64(7), ['tag']))

    def test_loader_refuses_legacy_weights_and_pickled_archive_members(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            legacy = directory / 'legacy.npy'
            np.save(legacy, {'conv': {'weights': [1, 2]}})
            with self.assertRaisesRegex(ValueError, 'Regenerate legacy'):
                Emitter()._load_weights(legacy)

            archive = directory / 'object.npz'
            manifest = '{"version": 1, "weights": ["dict", [["layer", ["array", "array_0"]]]]}'
            np.savez(archive, manifest=np.array(manifest), array_0=np.array(['non-executable'], dtype=object))
            with self.assertRaisesRegex(ValueError, 'Object arrays'):
                Emitter()._load_weights(archive)


class VerifiedDownloadTest(unittest.TestCase):
    def test_tensorflow_frozen_inference_receives_digest_without_duplicate_download(self):
        digest = 'a' * 64
        extractor = Mock()
        extractor.inference.return_value = []
        args = SimpleNamespace(framework='tensorflow', network='inception_v1_frozen',
                               path='models', image='sample.png', sha256=[digest])
        module = SimpleNamespace(tensorflow_extractor=lambda: extractor)
        with patch.dict(sys.modules, {'mmdnn.conversion.examples.tensorflow.extractor': module}):
            extractModel.extract_model(args)
        extractor.inference.assert_called_once_with('inception_v1', None, 'models', 'sample.png',
                                                    is_frozen=True, sha256=digest)
        extractor.download.assert_not_called()

    def test_only_verified_downloads_are_cached_and_extracted(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, 'w') as archive:
            archive.writestr('fixture/model.txt', 'weights')
        expected = hashlib.sha256(payload.getvalue()).hexdigest()

        with TemporaryDirectory() as directory, patch('urllib.request.build_opener') as opener:
            base = Path(directory)
            opener.return_value.open.side_effect = lambda *args, **kwargs: io.BytesIO(payload.getvalue())
            url = 'https://models.example/model.zip'
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                download_verified_file(url, '0' * 64, directory=base, auto_unzip=True)
            self.assertEqual(list(base.iterdir()), [])

            path = download_verified_file(url, expected, directory=base, auto_unzip=True)
            self.assertEqual(Path(path), base / 'model.zip')
            self.assertEqual((base / 'fixture' / 'model.txt').read_text(encoding='utf-8'), 'weights')
            Path(path).write_bytes(b'changed')

            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                download_verified_file(url, expected, directory=base, auto_unzip=True)
            self.assertEqual(opener.return_value.open.call_count, 2)

    def test_refuses_unpinned_downloads_and_plaintext_redirects(self):
        with TemporaryDirectory() as directory, patch('urllib.request.build_opener') as opener:
            url = 'https://models.example/model.zip'
            digest = hashlib.sha256(b'model').hexdigest()
            with self.assertRaisesRegex(ValueError, 'trusted SHA-256'):
                download_verified_file(url, None, directory=directory)
            with self.assertRaisesRegex(ValueError, 'non-HTTPS'):
                download_verified_file('http://models.example/model.zip', digest, directory=directory)
            opener.assert_not_called()

            def redirect(handler):
                handler.redirect_request(Request(url), None, 302, 'Found', {}, 'http://models.example/model.zip')
            opener.side_effect = redirect
            with self.assertRaisesRegex(ValueError, 'non-HTTPS'):
                download_verified_file(url, digest, directory=directory)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
