import json

import numpy as np


def save_weights(weights, filename):
    """Write arrays and their structure without serializing Python objects."""
    if not isinstance(weights, dict):
        raise ValueError('Expected a weight dictionary.')
    arrays = {}

    def pack(value):
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise ValueError('Weight names must be strings.')
            return ['dict', [[key, pack(item)] for key, item in value.items()]]
        if isinstance(value, (tuple, list)):
            return ['tuple' if isinstance(value, tuple) else 'list', [pack(item) for item in value]]
        if isinstance(value, (np.ndarray, np.generic)):
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise ValueError('Object arrays are not supported in weight files.')
            key = 'array_{}'.format(len(arrays))
            arrays[key] = array
            return ['scalar' if isinstance(value, np.generic) else 'array', key]
        if value is None or isinstance(value, (str, bool, int, float)):
            return ['value', value]
        raise ValueError('Unsupported weight value type: {}.'.format(type(value).__name__))

    manifest = json.dumps({'version': 1, 'weights': pack(weights)})
    with open(filename, 'wb') as stream:
        np.savez(stream, manifest=np.array(manifest), **arrays)


def load_weights(filename):
    import json
    import zipfile

    import numpy as np

    if filename is None:
        return None

    def unpack(item):
        kind, data = item
        if kind == 'dict':
            return {key: unpack(value) for key, value in data}
        if kind == 'tuple':
            return tuple(map(unpack, data))
        if kind == 'list':
            return list(map(unpack, data))
        if kind == 'array':
            return archive[data]
        if kind == 'scalar':
            return archive[data][()]
        if kind == 'value' and (data is None or isinstance(data, (str, bool, int, float))):
            return data
        raise ValueError('Unknown weight entry type: {!r}.'.format(kind))

    with open(filename, 'rb') as stream:
        if not zipfile.is_zipfile(stream):
            raise ValueError('Expected an MMdnn weight archive. Regenerate legacy pickle-based weights from the source model.')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if 'manifest' not in archive.files:
                raise ValueError('No manifest in the MMdnn weight archive.')
            manifest = json.loads(archive['manifest'].item())
            if (not isinstance(manifest, dict)) or (manifest.get('version') != 1):
                raise ValueError('Unsupported MMdnn weight archive version.')
            weights = unpack(manifest['weights'])
            if not isinstance(weights, dict):
                raise ValueError('The MMdnn weight archive must contain a weight dictionary.')
            return weights
