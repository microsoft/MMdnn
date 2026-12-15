def require_trusted_model(trust_model, format_name):
    if trust_model is not True:
        raise ValueError(
            '{} model files can execute code when loaded. '
            'Only load a model you trust, with --trust-model on the CLI or trust_model=True in Python.'
            .format(format_name))


def load_pytorch_model(filename, *, trust_model=False):
    require_trusted_model(trust_model, 'Pickled PyTorch')

    import inspect
    import torch

    # This converter needs the architecture, not a weights-only state dict.
    options = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    model = torch.load(filename, map_location='cpu', **options)
    if not isinstance(model, torch.nn.Module):
        raise ValueError('PyTorch conversion requires a complete model, not just its state dict.')
    return model
