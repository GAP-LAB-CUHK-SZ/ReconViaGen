"""Optional HyperScene source for the existing mixed training entry point."""
from pathlib import Path


def add_arguments(parser):
    parser.add_argument('--hyperscene-data-root', default=None,
                        help='Optional Cycles HyperScene source in --mix-train mode.')
    parser.add_argument('--hyperscene-voxel-source', default='legacy')
    parser.add_argument('--hyperscene-include-list', default=None)
    parser.add_argument('--hyperscene-val-list', default=None)


def build_source(args, builder, split, **kwargs):
    root = getattr(args, 'hyperscene_data_root', None)
    if root is None:
        return None
    train_list = args.hyperscene_include_list
    val_list = args.hyperscene_val_list
    if not train_list:
        raise ValueError('HyperScene requires --hyperscene-include-list')
    if val_list:
        train_scenes = {s.strip().split('/')[0] for s in Path(train_list).read_text().splitlines() if s.strip()}
        val_scenes = {s.strip().split('/')[0] for s in Path(val_list).read_text().splitlines() if s.strip()}
        if train_scenes & val_scenes:
            raise ValueError('HyperScene train/validation scene overlap')
    list_path = train_list if split == 'train' else val_list
    if list_path is None:
        return None
    # Other mixed sources may use a learned-depth cache. HyperScene always uses
    # the shared depth rendered from its own native mesh.
    kwargs['pointmap_source'] = 'gt'
    return builder(root, args.hyperscene_voxel_source, list_path, f'HyperScene {split}', **kwargs)
