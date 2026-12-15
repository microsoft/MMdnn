from importlib import import_module, util
from importlib.machinery import SourceFileLoader
import os
import sys

from six import text_type as _text_type


_FRAMEWORKS = ('caffe', 'cntk', 'keras', 'mxnet', 'pytorch', 'tensorflow', 'onnx')


class _NetworkSourceLoader(SourceFileLoader):
    def get_code(self, fullname):
        # Execute the selected source, not a bytecode cache next to it.
        return self.source_to_code(self.get_data(self.path), self.path)


def dump_code(framework, network_filepath, weight_filepath, dump_filepath, dump_tag, *, trust_network_code=False):
    if trust_network_code is not True:
        raise ValueError('This command executes the network Python file. Use --trust-network-code only for code you trust.')
    if framework not in _FRAMEWORKS:
        raise NotImplementedError("{} saver is not finished yet.".format(framework))

    network_filepath = os.fspath(network_filepath)
    if network_filepath.endswith('.py'):
        network_filepath = network_filepath[:-3]
    source_path = os.path.abspath(network_filepath + '.py')
    if not os.path.isfile(source_path):
        raise FileNotFoundError(source_path)
    save_model = import_module('mmdnn.conversion.{}.saver'.format(framework)).save_model
    loader = _NetworkSourceLoader('MainModel', source_path)
    spec = util.spec_from_file_location(loader.name, source_path, loader=loader)
    module = util.module_from_spec(spec)
    previous_module = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        loader.exec_module(module)
        if framework == 'tensorflow':
            save_model(module, network_filepath, weight_filepath, dump_filepath, dump_tag)
        else:
            save_model(module, network_filepath, weight_filepath, dump_filepath)
    finally:
        if previous_module is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous_module
    return 0


def _get_parser():
    import argparse

    parser = argparse.ArgumentParser(description='Dump the model code into target model.')

    parser.add_argument(
        '-f', '--framework', type=_text_type, choices=_FRAMEWORKS,
        required=True,
        help='Format of model at srcModelPath (default is to auto-detect).'
    )

    parser.add_argument(
        '-in', '--inputNetwork',
        type=_text_type,
        required=True,
        help='Path to the model network architecture file.')

    parser.add_argument(
        '-iw', '--inputWeight',
        type=_text_type,
        required=True,
        help='Path to the model network weight file.')

    parser.add_argument(
        '--trust-network-code', action='store_true',
        help='Confirm the input Python file is trusted and allow it to run.')

    parser.add_argument(
        '-o', '-om', '--outputModel',
        type=_text_type,
        required=True,
        help='Path to save the target model')

    parser.add_argument(
        '--dump_tag',
        type=_text_type,
        default=None,
        help='Tensorflow model dump type',
        choices=['SERVING', 'TRAINING'])

    return parser


def _main():
    parser = _get_parser()
    args = parser.parse_args()
    ret = dump_code(args.framework, args.inputNetwork, args.inputWeight, args.outputModel,
                    args.dump_tag, trust_network_code=args.trust_network_code)
    sys.exit(int(ret))


if __name__ == '__main__':
    _main()
