#----------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License. See License.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

from six import text_type as _text_type


def generate_label(predict, label_file, offset):
    import os

    if not os.path.exists(label_file):
        return predict

    with open(label_file, 'r') as f:
        labels = [l.rstrip() for l in f]

    ret = []
    for i, j in predict:
        ret.append((labels[i - offset], i, j))

    return ret

def extract_model(args):
    if args.framework == 'caffe':
        from mmdnn.conversion.examples.caffe.extractor import caffe_extractor
        extractor = caffe_extractor()

    elif args.framework == 'keras':
        from mmdnn.conversion.examples.keras.extractor import keras_extractor
        extractor = keras_extractor()

    elif args.framework == 'tensorflow' or args.framework == 'tf':
        from mmdnn.conversion.examples.tensorflow.extractor import tensorflow_extractor
        extractor = tensorflow_extractor()

    elif args.framework == 'mxnet':
        from mmdnn.conversion.examples.mxnet.extractor import mxnet_extractor
        extractor = mxnet_extractor()

    elif args.framework == 'cntk':
        from mmdnn.conversion.examples.cntk.extractor import cntk_extractor
        extractor = cntk_extractor()

    elif args.framework == 'pytorch':
        from mmdnn.conversion.examples.pytorch.extractor import pytorch_extractor
        extractor = pytorch_extractor()

    elif args.framework == 'darknet':
        from mmdnn.conversion.examples.darknet.extractor import darknet_extractor
        extractor = darknet_extractor()

    elif args.framework == 'coreml':
        from mmdnn.conversion.examples.coreml.extractor import coreml_extractor
        extractor = coreml_extractor()

    else:
        raise ValueError("Unknown framework [{}].".format(args.framework))

    tensorflow = args.framework in ('tensorflow', 'tf')
    if tensorflow or args.framework == 'keras':
        if args.sha256 and len(args.sha256) != 1:
            raise ValueError('This framework accepts one trusted SHA-256 digest per model download.')
        digest = args.sha256[0] if args.sha256 else None
    elif args.sha256 and args.framework != 'caffe':
        raise ValueError('--sha256 is only supported for Caffe, Keras, and TensorFlow downloads.')

    if tensorflow and args.network and args.image:
        # TensorFlow inference verifies and extracts its own checkpoint.
        suffix = '_frozen'
        is_frozen = args.network.endswith(suffix)
        network = args.network[:-len(suffix)] if is_frozen else args.network
        predict = extractor.inference(network, None, args.path, args.image,
                                      is_frozen=is_frozen, sha256=digest)
    else:
        if args.framework == 'caffe':
            files = extractor.download(args.network, args.path, sha256=args.sha256)
        elif tensorflow or args.framework == 'keras':
            files = extractor.download(args.network, args.path, sha256=digest)
        else:
            files = extractor.download(args.network, args.path)

        if not files or not args.image:
            return
        if args.framework == 'keras':
            predict = extractor.inference(args.network, files, args.path, args.image, trust_model=args.trust_model)
        elif args.framework == 'pytorch':
            predict = extractor.inference(args.network, files, args.image, trust_model=args.trust_model)
        else:
            predict = extractor.inference(args.network, files, args.path, args.image)

    if isinstance(predict, list):
        print(predict)
    elif predict.ndim == 1:
        offset = 1 if predict.shape[0] == 1001 else 0
        top_indices = predict.argsort()[-5:][::-1]
        top_predictions = [(i, predict[i]) for i in top_indices]
        for line in generate_label(top_predictions, args.label, offset):
            print(line)
    else:
        print(predict.shape)
        print(predict)



def _main():
    import argparse

    parser = argparse.ArgumentParser(description='Extract pre-trained models for frameworks.')

    parser.add_argument(
        '--framework', '-f',
        type=_text_type,
        required=True,
        choices=["caffe", "cntk", "mxnet", "keras", "tensorflow", 'tf', 'pytorch', 'darknet', 'coreml'],
        help="Framework name")

    parser.add_argument(
        '--network', '-n',
        type=_text_type,
        default=None,
        help='Path to the model network file of the external tool (e.g caffe prototxt, keras json')

    parser.add_argument(
        '--sha256', nargs='+',
        help='Trusted SHA-256 digest for TensorFlow or third-party Keras; for Caffe, supply prototxt then caffemodel digests.')

    parser.add_argument(
        '--trust-model', action='store_true',
        help='Allow a trusted full PyTorch or third-party Keras model to execute code when loaded for inference.')

    parser.add_argument(
        '-i', '--image',
        type=_text_type, help='Test Image Path')

    parser.add_argument(
        '--path', '-p', '-o',
        type=_text_type,
        default='./',
        help='Path to save the pre-trained model files (e.g keras h5)')


    parser.add_argument(
        '-l', '--label',
        type=_text_type,
        default='mmdnn/conversion/examples/data/imagenet_1000.txt',
        help='Path of label.')

    args = parser.parse_args()
    extract_model(args)


if __name__ == '__main__':
    _main()
