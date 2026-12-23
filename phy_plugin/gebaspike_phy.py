"""gebaSpike cleaning as a Phy plugin (prototype).

Select a cluster and press Alt+C. Enter how many percent of its spikes to split off, and optionally a mode, for
example "10" or "10 neighbors". The most suspicious spikes move to a new cluster, so that you can look at them next to
the rest. Not convinced? Undo (Ctrl+Z) puts them back. Alt+M says whether the cluster looks like two cells.

Install
    1. In the Python environment of Phy:  pip install --no-deps <folder of gebaSpike>
    2. Start Phy once, then copy this file to .phy/plugins in your home folder (make the folder if it is missing).
    3. Add at the end of .phy/phy_config.py:  c.TemplateGUI.plugins = ['GebaSpikePlugin']
       The line  c.Plugins.dirs = [...]  that Phy wrote there must stay.

The plugin needs the raw data (the .dat file in params.py) or, for the neighbors mode, pc_features.npy.
"""
import logging

import numpy as np
from phy import IPlugin, connect
from phylib.io.traces import extract_waveforms

from spike_cleaning import MODES, looks_like_two_cells, neighbor_score, suspicion

logger = logging.getLogger('phy')

N_CHANNELS = 8          # channels around the largest one
MAX_OWN = 60000         # larger clusters are not read as a whole
MAX_OTHER = 15000       # spikes of the clusters nearby
MIN_SPIKES = 300
MODE = 'combined'


def nearby_channels(model, channel, n=N_CHANNELS):
    """The n channels closest to a channel, on the same shank."""
    d = np.linalg.norm(model.channel_positions - model.channel_positions[channel], axis=1).astype(float)
    if model.channel_shanks is not None:
        d[model.channel_shanks != model.channel_shanks[channel]] = np.inf
    order = np.argsort(d, kind='stable')[:n]
    return np.sort(order[np.isfinite(d[order])])


def read_waveforms(controller, spike_ids, channels):
    """Waveforms from 1 ms before to 1 ms after each spike, as spikes x channels x samples; None without raw data.

    Data that are not high-pass filtered are filtered here, with 3 ms more on each side so that the edges do no harm.
    """
    model = controller.model
    if model.traces is None:
        return None
    filtered = getattr(model, 'hp_filtered', True)
    ms = model.sample_rate / 1000.
    half, extra = int(round(ms)), 0 if filtered else int(round(3 * ms))
    parts = []
    for i in range(0, len(spike_ids), 2000):
        x = extract_waveforms(model.traces, model.spike_samples[spike_ids[i:i + 2000]], channels,
                              n_samples_waveforms=2 * (half + extra))
        x = np.asarray(x, dtype=np.float32)
        if not filtered:
            f = controller.raw_data_filter
            shown = f.current
            try:
                x = np.asarray(f.apply(x - np.median(x, axis=1)[:, None, :], axis=1, name='high_pass'), dtype=np.float32)
            finally:
                f.set(shown)            # leave the view of the user as it was
            x = x[:, extra:extra + 2 * half]
        parts.append(x)
    return np.concatenate(parts).transpose(0, 2, 1)


def read_features(controller, spike_ids, channels):
    """Principal components from pc_features.npy, or None. Spikes without features are left out by the caller."""
    x = controller.model.get_features(spike_ids, channels)
    if x is None:
        return None
    x = np.asarray(x, dtype=float).reshape(len(spike_ids), -1)
    return np.nan_to_num(x)


class GebaSpikePlugin(IPlugin):

    def attach_to_controller(self, controller):

        def message(text):
            logger.info('gebaSpike: %s', text)
            if getattr(self, 'gui', None) is not None:
                self.gui.status_message = 'gebaSpike: ' + text

        def gather(cluster_id):
            """Spikes of the cluster and of the clusters nearby, and the channels to look at."""
            model, clusters = controller.model, controller.supervisor.clustering.spike_clusters
            own = np.where(clusters == cluster_id)[0]
            best = controller.get_best_channel(cluster_id)
            channels = nearby_channels(model, best)
            around = [c for c in controller.supervisor.clustering.cluster_ids
                      if c != cluster_id and controller.get_best_channel(c) in channels]
            other = np.where(np.isin(clusters, around))[0]
            if len(other):
                # leave out a second detection of the same spike
                t, to = model.spike_times[own], model.spike_times[other]
                t = np.sort(t)
                i = np.searchsorted(t, to)
                gap = np.minimum(np.abs(to - t[np.clip(i, 0, len(t) - 1)]), np.abs(to - t[np.clip(i - 1, 0, len(t) - 1)]))
                other = other[gap >= 0.0005]
            if len(other) > MAX_OTHER:
                other = np.sort(np.random.default_rng(0).choice(other, MAX_OTHER, replace=False))
            return own, other, channels

        def score(cluster_id, mode):
            own, other, channels = gather(cluster_id)
            if len(own) < MIN_SPIKES:
                return own, None, 'the cluster has fewer than %d spikes' % MIN_SPIKES
            if len(own) > MAX_OWN:
                return own, None, 'the cluster has more than %d spikes' % MAX_OWN
            if mode in ('combined', 'standard', 'neighbors') and len(other) < 100:
                mode = {'combined': 'trained', 'standard': 'limits', 'neighbors': None}[mode]
                if mode is None:
                    return own, None, 'there are no other clusters nearby to compare with'
            w = read_waveforms(controller, own, channels)
            if w is None:
                a = read_features(controller, own, channels)
                if a is None or len(other) < 100:
                    return own, None, 'neither the raw data nor pc_features.npy can be read'
                b = read_features(controller, other, channels)
                s = np.maximum(np.concatenate([a, b]).std(0), 1e-9)
                return own, neighbor_score(a / s, b / s, np.random.default_rng(0)), 'neighbors (no raw data)'
            v = read_waveforms(controller, other, channels) if len(other) >= 100 else w[:0]
            if len(channels) < 4 and mode in ('combined', 'trained'):
                mode = 'standard' if len(v) else 'limits'
            return own, suspicion(w, v, mode), mode

        def split_off(percent, mode=MODE):
            selected = controller.supervisor.selected
            if len(selected) != 1:
                return message('select one cluster first.')
            percent, mode = float(percent), str(mode).lower()
            if not 0 < percent <= 50 or mode not in MODES:
                return message('enter a percentage up to 50 and, if you like, a mode: %s.' % ', '.join(MODES))
            own, s, used = score(selected[0], mode)
            if s is None:
                return message(used + '; nothing was split.')
            n = int(round(percent / 100. * len(own)))
            if n == 0:
                return message('that is less than one spike.')
            labels = np.zeros(len(own), dtype=int)
            labels[np.argsort(s, kind='stable')[len(own) - n:]] = 1
            controller.supervisor.actions.split(own, labels)
            message('%d of %d spikes split off cluster %d (%s). Ctrl+Z puts them back.' % (n, len(own), selected[0], used))

        def two_cells():
            selected = controller.supervisor.selected
            if len(selected) != 1:
                return message('select one cluster first.')
            own, _, channels = gather(selected[0])
            if len(own) < MIN_SPIKES:
                return message('the cluster has fewer than %d spikes.' % MIN_SPIKES)
            if len(own) > 12000:
                own = np.sort(np.random.default_rng(0).choice(own, 12000, replace=False))
            w = read_waveforms(controller, own, channels)
            if w is None:
                return message('the raw data cannot be read.')
            flag, valley = looks_like_two_cells(w)
            message('cluster %d %s (dip %.2f; 1 = one lump, 0 = two far apart).' % (
                selected[0], 'LOOKS LIKE TWO CELLS' if flag else 'looks like one cell', valley))

        self.score, self.split_off, self.two_cells = score, split_off, two_cells      # for scripts and tests

        @connect
        def on_gui_ready(sender, gui):
            self.gui = gui

            @controller.supervisor.actions.add(shortcut='alt+c', prompt=True, prompt_default=lambda: '10')
            def gebaspike_clean(percent, mode=MODE):
                """gebaSpike: percent to split off, and mode"""
                split_off(percent, mode)

            @controller.supervisor.actions.add(shortcut='alt+m')
            def gebaspike_two_cells():
                """gebaSpike: does this cluster look like two cells?"""
                two_cells()
