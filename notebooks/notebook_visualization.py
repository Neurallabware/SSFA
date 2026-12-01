"""Notebook viewers; contours use mask > 0 directly, without morphology or smoothing."""
from pathlib import Path
import re

import numpy as np
import tifffile
from scipy.io import loadmat
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from skimage.measure import find_contours

def numbered_tiffs(folder):
    result = {}
    for path in Path(folder).iterdir():
        if path.is_file() and path.suffix.lower() in {'.tif', '.tiff'} and path.stem.isdecimal():
            key = int(path.stem)
            if key in result:
                raise ValueError(f'Duplicate recording ID {key}: {folder}')
            result[key] = path
    return dict(sorted(result.items()))


class Movie:
    """Read frames lazily where possible; cache only 2D projections."""
    def __init__(self, path):
        self.path = Path(path)
        with tifffile.TiffFile(path) as tf:
            self.original_shape = tf.series[0].shape
        if len(self.original_shape) not in (2, 3):
            raise ValueError(f'Expected (T,H,W) or (H,W): {path}: {self.original_shape}')
        self.shape = self.original_shape if len(self.original_shape) == 3 else (1, *self.original_shape)
        try:
            self.mapped = tifffile.memmap(path, mode='r').reshape(self.shape)
        except (ValueError, OSError):
            self.mapped = None
        self.projections = {}
        self._volume_cache = None

    def frame(self, index):
        if not 0 <= index < self.shape[0]:
            raise IndexError(index)
        if self.mapped is not None:
            return np.asarray(self.mapped[index])
        if len(self.original_shape) == 2:
            return tifffile.imread(self.path)
        if self._volume_cache is not None:
            return self._volume_cache[index]
        with tifffile.TiffFile(self.path) as tf:
            if len(tf.pages) == self.shape[0]:
                return tf.pages[index].asarray()
            # Some TIFFs encode a full volume in one page.
            self._volume_cache = tf.series[0].asarray()
            return self._volume_cache[index]

    def image(self, mode='Frame', frame=0):
        if mode == 'Frame':
            return self.frame(frame)
        if mode not in {'Mean', 'Max', 'Std'}:
            raise ValueError(mode)
        if mode not in self.projections:
            if self.mapped is None and self._volume_cache is None:
                self._volume_cache = tifffile.imread(self.path).reshape(self.shape)
            total = np.zeros(self.shape[1:], np.float64)
            square = np.zeros_like(total)
            maximum = np.full_like(total, -np.inf)
            for i in range(self.shape[0]):
                x = self.frame(i).astype(np.float64)
                total += x
                square += x*x
                np.maximum(maximum, x, out=maximum)
            mean = total / self.shape[0]
            self.projections.update(Mean=mean, Max=maximum,
                Std=np.sqrt(np.maximum(square/self.shape[0] - mean*mean, 0)))
        return self.projections[mode]


def contrast_limits(images):
    values = np.concatenate([np.asarray(x).ravel() for x in images])
    lo, hi = np.percentile(values, [1, 99])
    return float(lo), float(hi if hi > lo else lo+1)


def compare_movies(raw, rmbg, mode='Frame', frame=0, shared_scale=True):
    if raw.shape != rmbg.shape:
        raise ValueError(f'Raw/RMBG shape mismatch: {raw.shape} vs {rmbg.shape}')
    images = [raw.image(mode, frame), rmbg.image(mode, frame)]
    shared = contrast_limits(images)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, image, title in zip(axes, images, ['1p raw', 'SSFA background removed']):
        limits = shared if shared_scale else contrast_limits([image])
        im = ax.imshow(image, cmap='gray', origin='upper', interpolation='nearest', vmin=limits[0], vmax=limits[1])
        ax.set_title(title); ax.set_axis_off()
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.suptitle(f'{mode}' + (f' — frame {frame}' if mode == 'Frame' else '') +
                 (' | shared intensity scale' if shared_scale else ' | independent display contrast'))
    return fig


def mask_paths(mask):
    # Padding closes edge-touching outlines; all holes and disconnected components remain.
    return [(path - 1)[:, ::-1] for path in find_contours(np.pad(mask.astype(np.uint8), 1), 0.5)]


def draw_masks(ax, masks, color, linewidth=0.7, linestyle='solid'):
    paths = [path for mask in masks for path in mask_paths(mask)]
    if paths:
        ax.add_collection(LineCollection(paths, colors=color, linewidths=linewidth, linestyles=linestyle))


def spatial_axis(ax, shape, title):
    h, w = shape
    ax.set(xlim=(-0.5,w-0.5), ylim=(h-0.5,-0.5), aspect='equal', xticks=[], yticks=[])
    ax.set_title(title)
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_color('0.55'); spine.set_linewidth(0.7)


def _widgets():
    try:
        import ipywidgets as widgets
        from IPython.display import display,clear_output
    except ImportError as exc:
        raise ImportError('Install ipywidgets in the notebook kernel: %pip install "ipywidgets>=8,<9"') from exc
    return widgets,display,clear_output


def _show(output, render):
    _,display,clear_output=_widgets()
    with output:
        clear_output(wait=True)
        try:
            fig=render();display(fig);plt.close(fig)
        except Exception as exc:
            print(f'{type(exc).__name__}: {exc}')


def movie_viewer(raw_dir,rmbg_dir,session=None):
    w,display,_=_widgets()
    raw_files,rmbg_files=numbered_tiffs(raw_dir),numbered_tiffs(rmbg_dir)
    ids=sorted(set(raw_files)&set(rmbg_files))
    if not ids: raise FileNotFoundError('No sessions with both raw and RMBG TIFF files.')
    if session is None: session=ids[0]
    if session not in ids: raise FileNotFoundError(f'Session {session} needs both raw and RMBG TIFF files.')
    recording=w.SelectionSlider(options=ids,value=session,description='Session',continuous_update=False)
    shared=w.Checkbox(value=True,description='Shared intensity scale')
    mode=w.Dropdown(options=['Frame','Mean','Max','Std'],value='Std',description='View')
    frame=w.IntSlider(description='Frame (0)',continuous_update=False,disabled=True)
    output=w.Output();state={}
    def render():
        frame.disabled=mode.value!='Frame'
        fig=compare_movies(state['raw'],state['rmbg'],mode=mode.value,frame=frame.value,shared_scale=shared.value)
        label=f'frame {frame.value}' if mode.value=='Frame' else ('temporal SD' if mode.value=='Std' else mode.value)
        fig.suptitle(f'Session {recording.value} | {label}')
        return fig
    def load(change=None):
        state['raw'],state['rmbg']=Movie(raw_files[recording.value]),Movie(rmbg_files[recording.value])
        frame.max=min(state['raw'].shape[0],state['rmbg'].shape[0])-1
        frame.value=0
        _show(output,render)
    recording.observe(load,names='value')
    shared.observe(lambda change:_show(output,render),names='value')
    mode.observe(lambda change:_show(output,render),names='value')
    frame.observe(lambda change:_show(output,render),names='value')
    load()
    return w.VBox([recording,w.HBox([mode,shared]),frame,output])


def training_sample_viewer(model_dir,session=None,patch_index=1):
    w,display,clear=_widgets()
    root=Path(model_dir)/'vis_train'
    folder=root if session is None else root/f'{session}_{patch_index}'
    if session is None and not any(root.glob('Epoch*_*.tiff')):
        # Also allow browsing previous fixed samples without requiring configuration.
        candidates=sorted(
            (p for p in root.glob('*') if p.is_dir() and re.fullmatch(r'\d+_\d+',p.name)
             and any(p.glob('Epoch*_*.tiff'))),
            key=lambda p:tuple(map(int,p.name.split('_'))),
        )
        if candidates: folder=candidates[0]
    files={}
    for path in folder.glob('Epoch*_*.tiff'):
        match=re.fullmatch(r'Epoch(\d+)_(.+)\.tiff',path.name)
        if match:files.setdefault(int(match[1]),{})[match[2]]=path
    if not files:raise FileNotFoundError(f'No training sample TIFFs: {folder}. Run training first.')
    epoch=w.SelectionSlider(options=sorted(files),description='Epoch',continuous_update=False)
    kind=w.Dropdown(description='Image')
    output=w.Output();state={}
    def render():
        movie=state['movie'];im=movie.image('Std');lo,hi=contrast_limits([im])
        fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True)
        ax.imshow(im,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest');ax.set_axis_off()
        ax.set_title(f'{folder.name} | epoch {epoch.value} | {kind.value} | temporal SD')
        return fig
    def load(change=None):
        if state.get('updating'):return
        state['updating']=True
        try:
            choices=sorted(files[epoch.value]);previous=kind.value
            kind.options=choices;kind.value=previous if previous in choices else ('input' if 'input' in choices else choices[0])
            state['movie']=Movie(files[epoch.value][kind.value])
        finally:state['updating']=False
        _show(output,render)
    epoch.observe(load,names='value');kind.observe(load,names='value')
    load()
    source='Last-batch sample (session not recorded)' if folder==root else f'Fixed sample {folder.name}'
    return w.VBox([w.Label(source),w.HBox([epoch,kind]),output])


def segmentation_viewer(final_dir, fps=15):
    """Browse predicted masks and their corresponding activity traces."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be positive.')
    widgets, _, _ = _widgets()
    final_dir = Path(final_dir)
    masks = numbered_tiffs(final_dir / 'seg')
    signals = {rec: final_dir / 'sig' / path.with_suffix('.mat').name
               for rec, path in masks.items()}
    sessions = [rec for rec in masks if signals[rec].is_file()]
    if not sessions:
        raise FileNotFoundError(f'No paired mask TIFF and signal MAT files in {final_dir}.')

    recording = widgets.Dropdown(options=sessions, description='Session')
    neuron = widgets.Dropdown(description='Neuron')
    output = widgets.Output()
    movie = traces = None

    def render():
        fig, (spatial, temporal) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        spatial_axis(spatial, movie.shape[1:], 'Predicted mask')
        temporal.set(xlabel='Time (s)', ylabel='Activity')
        if neuron.value is None:
            fig.suptitle(f'Session {recording.value} | No predicted neurons')
        else:
            index = neuron.value - 1
            draw_masks(spatial, [movie.frame(index) > 0], 'tab:blue')
            trace = traces[index]
            temporal.plot(np.arange(trace.size) / fps, trace)
            fig.suptitle(f'Session {recording.value} | Neuron {neuron.value}')
        return fig

    def redraw(change=None):
        _show(output, render)

    def load(change=None):
        nonlocal movie, traces
        rec = recording.value
        movie = Movie(masks[rec])
        traces = np.asarray(loadmat(signals[rec])['temporal_sig'])
        if traces.ndim != 2 or traces.shape[0] != movie.shape[0]:
            raise ValueError(f'Session {rec}: masks {movie.shape} and traces {traces.shape} do not align.')
        neuron.unobserve(redraw, names='value')
        try:
            neuron.options = tuple(range(1, movie.shape[0] + 1))
            neuron.value = 1 if neuron.options else None
            neuron.disabled = not neuron.options
        finally:
            neuron.observe(redraw, names='value')
        redraw()

    neuron.observe(redraw, names='value')
    recording.observe(load, names='value')
    load()
    return widgets.VBox([widgets.HBox([recording, neuron]), output])
