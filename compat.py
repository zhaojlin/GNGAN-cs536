# fixes so pytorch-gan-metrics 0.3.2 runs on newer torch/scipy (Colab)
import inspect
import os
import sys
import types

# our checkpoints contain numpy values, so weights_only loading fails
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')

# torchvision.models.utils no longer exists
try:
    import torchvision.models.utils
except ImportError:
    from torch.hub import load_state_dict_from_url
    shim = types.ModuleType('torchvision.models.utils')
    shim.load_state_dict_from_url = load_state_dict_from_url
    sys.modules['torchvision.models.utils'] = shim

# newer scipy dropped the disp argument of sqrtm
from scipy import linalg

if 'disp' not in inspect.signature(linalg.sqrtm).parameters:
    _sqrtm = linalg.sqrtm

    def _sqrtm_compat(a, disp=True):
        result = _sqrtm(a)
        return result if disp else (result, None)

    linalg.sqrtm = _sqrtm_compat
