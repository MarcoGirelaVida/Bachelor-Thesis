import torch
from torch._dynamo import OptimizedModule
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist


def load_pretrained_weights(network, fname, verbose=False):
    """
    Transfers all weights between matching keys in state_dicts. matching is done by name and we only transfer if the
    shape is also the same. Segmentation layers (the 1x1(x1) layers that produce the segmentation maps)
    identified by keys ending with '.seg_layers') are not transferred!

    If the pretrained weights were obtained with a training outside nnU-Net and DDP or torch.optimize was used,
    you need to change the keys of the pretrained state_dict. DDP adds a 'module.' prefix and torch.optim adds
    '_orig_mod'. You DO NOT need to worry about this if pretraining was done with nnU-Net as
    nnUNetTrainer.save_checkpoint takes care of that!

    """
    if dist.is_initialized():
        saved_model = torch.load(fname, map_location=torch.device('cuda', dist.get_rank()), weights_only=False)
    else:
        saved_model = torch.load(fname, weights_only=False)
    pretrained_dict = saved_model['network_weights']

    skip_strings_in_pretrained = [
        '.seg_layers.',
        # Skip stem when starting from a pretrained checkpoint, because the first layer of the neural network wont fit 
        # the defined architecture in 3d fullres configuration
        'stem' 
    ]

    if isinstance(network, DDP):
        mod = network.module
    else:
        mod = network
    if isinstance(mod, OptimizedModule):
        mod = mod._orig_mod

    # Opt-in input-channel expansion. Networks that widen the CT input (e.g. the
    # multi-window trainers, which feed identity + extra HU windows) set this flag in
    # their build_network_architecture. Their stem differs from a 1-channel checkpoint
    # ONLY in the conv's input-channel dimension, so it is surgically transferable
    # rather than skippable: the pretrained kernel goes on channel 0 (which those
    # trainers define as the identity channel) and the added channels start at ZERO.
    # The network is then numerically identical to the pretrained one at step 0.
    # Inert for every other trainer -- the attribute simply is not set.
    expand_input = bool(getattr(mod, '_nnunet_expand_input_from_1ch', False))

    # Opt-in full transfer for a SAME-TASK continuation. Both default skips exist for
    # cross-task pretraining: 'stem' because the first layer often does not fit, and
    # '.seg_layers.' because the label set differs. When a trainer continues on the same
    # dataset with the same labels, keeping a random stem and a random output head
    # discards most of what makes the checkpoint worth starting from. Dropping the skips
    # is safe: anything whose shape genuinely differs still falls through to the
    # warn-and-reinitialise path below (or, for a 1 -> N input widening, to the
    # expansion path).
    if bool(getattr(mod, '_nnunet_same_task_continuation', False)) or expand_input:
        skip_strings_in_pretrained = [s for s in skip_strings_in_pretrained
                                      if s not in ('stem', '.seg_layers.')]

    model_dict = mod.state_dict()
    # Warn (don't assert) for missing keys or shape mismatches — allows partial weight transfer
    # when architectures differ (e.g. different number of stages between pretrained and fine-tuned model).
    missing_keys, shape_mismatch_keys = [], []
    for key, _ in model_dict.items():
        if all([i not in key for i in skip_strings_in_pretrained]):
            if key not in pretrained_dict:
                missing_keys.append(key)
            elif model_dict[key].shape != pretrained_dict[key].shape:
                shape_mismatch_keys.append(key)
    expanded_dict = {}
    if expand_input:
        for key in list(shape_mismatch_keys):
            ms, ps = model_dict[key].shape, pretrained_dict[key].shape
            # only a 5D conv kernel differing purely in the input-channel dim, 1 -> N
            if (len(ms) == 5 and len(ps) == 5 and ps[1] == 1 and ms[1] > 1
                    and ms[0] == ps[0] and tuple(ms[2:]) == tuple(ps[2:])):
                w = torch.zeros(ms, dtype=pretrained_dict[key].dtype)
                w[:, :1] = pretrained_dict[key]
                expanded_dict[key] = w
                shape_mismatch_keys.remove(key)
        if expanded_dict:
            print(f"[MultiWindow] expanded {len(expanded_dict)} input-conv kernel(s) 1 -> "
                  f"{model_dict[next(iter(expanded_dict))].shape[1]} channels "
                  f"(pretrained kernel on ch0, added channels zero-initialised)")

    if missing_keys:
        print(f"[WARNING] {len(missing_keys)} key(s) missing in pretrained weights — "
              f"will be randomly initialized: {missing_keys[:5]}{'...' if len(missing_keys) > 5 else ''}")
    if shape_mismatch_keys:
        print(f"[WARNING] {len(shape_mismatch_keys)} key(s) have shape mismatch — "
              f"will be randomly initialized: {shape_mismatch_keys[:5]}{'...' if len(shape_mismatch_keys) > 5 else ''}")

    skip_keys = set(missing_keys + shape_mismatch_keys)
    pretrained_dict = {k: v for k, v in pretrained_dict.items()
                       if k in model_dict.keys()
                       and k not in skip_keys
                       and all([i not in k for i in skip_strings_in_pretrained])}

    model_dict.update(pretrained_dict)
    model_dict.update(expanded_dict)

    print("################### Loading pretrained weights from file ", fname, '###################')
    if verbose:
        print("Below is the list of overlapping blocks in pretrained model and nnUNet architecture:")
        for key, value in pretrained_dict.items():
            print(key, 'shape', value.shape)
        print("################### Done ###################")
    mod.load_state_dict(model_dict)
