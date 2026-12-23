# gebaSpike
This is a Python Package created to spike sort in-vivo electrophysiology data recorded using DaqUSB (or converted to the Tint format). This program is minimalistic and was essentially just created to speed up the time I spend sorting/cleaning spikes.

# Requirements
Since it utilizes PyQt5 as the GUI framework it should be available to a wide variety of Python versions and Operating Systems. However it was only tested on Python 3.7 with Windows 10. I do recommend using the latest version of Python as it makes it easy to download some of these C++ based dependencies. 

# Installation (version 1.2.0 and later)
Use an environment of its own, for example with conda:

    conda create -n gebaspike python=3.12
    conda activate gebaspike
    pip install PyQt5==5.15.10 PyQt5-Qt5==5.15.2 PyQt5-sip==12.15.0
    pip install .
    python -m gebaSpike

The first start can take a while. The PyQt5 versions are the tested ones.

The original 2020 version is kept under the tag `v1.1.0`. It needs older libraries: Python 3.9, `pyqtgraph==0.11.1` and `numpy==1.23.5` work.

# Mouse and keys
| Do this | To |
|---|---|
| Right click a cell (or shift + left click) | open it in its own window, one channel at a time |
| Drag a line across the waveforms, then press ` or the middle mouse button | cut the spikes that cross the line |
| Shift + right click a cell (right click in its own window) | save its figure |
| Drag, scroll or double click the feature panel | rotate, zoom or reset it |

# Automatic cleaning (prototype)
Trims the most suspicious spikes from every cluster without opening the GUI:

    gebaspike-clean session.1 session_1.cut --percent 10

It writes a new `_cleaned.cut` file and a report and never changes the input files. The percentage is your choice: the scores say which spikes are the most suspicious, not how many are wrong. A clean cluster loses real spikes. Check the result in the GUI.

The report gives isolation distance, L-ratio and the percent of intervals under 2 ms before and after, and for random cuts of the same size. Removed spikes count as noise.

To clean all sorted tetrodes in a folder and its subfolders, for example after a ConSort batch:

    gebaspike-clean-all FOLDER

It cleans every pair `session.N` + `session_N.cut`, writes `session_N_cleaned.cut` next to it, and lists all clusters in `cleaning_summary.csv`. Finished tetrodes are skipped, so the same command continues after a stop or a new sort.

| Option | Does |
|---|---|
| `--out-dir OTHER` | writes nothing in FOLDER; makes the same subfolders in OTHER, with the .cut files under their original names |
| `--copy-data` | with `--out-dir`: also copies the tetrode, .set, .pos and .eeg files, so that the sessions open there (.clu files are not made) |
| `--jobs 4` | cleans four tetrodes at the same time (default 2) |
| `--only-if-better` | leaves a cluster as it was if its isolation distance would not rise |
| `--stitched` | for sessions that were joined, sorted as one and split again: cleans all sessions in a folder together, so each unit gets one decision and one cut. The report shows its spikes and removed spikes per session. Not for sessions that were sorted separately |
| `--list` | only shows what would be cleaned |

For ConSort, install it in ConSort's environment with `pip install --no-deps .`

`--mode` chooses how the spikes are picked:

| Mode | Picks spikes that |
|---|---|
| limits | leave upper and lower limits near the peak and trough |
| neighbors | sit closer to other clusters than to their own |
| standard | stand out by limits or neighbors |
| trained | look like those that an expert removed by hand (one person's cuts, mouse entorhinal tetrodes) |
| combined (default) | stand out on average over limits, neighbors and trained |

Clusters that look like two cells are flagged and left alone, unless you add `--cut-flagged`. The check misses some merged clusters, so no flag is no proof of a single cell.

From Python, with any number of channels:

    from spike_cleaning import suspicion, looks_like_two_cells
    score = suspicion(own, other)     # waveforms: spikes x channels x samples; high = suspicious

# Phy plugin (prototype)
Tested with Phy 2.1.0 on Linux.

1. In the Python environment of Phy: `pip install --no-deps <folder of gebaSpike>`
2. Start Phy once, so that it makes the folder `.phy` in your home folder. Copy `phy_plugin/gebaspike_phy.py` to `.phy/plugins` (make that folder if it is missing).
3. Add this line at the end of `.phy/phy_config.py`: `c.TemplateGUI.plugins = ['GebaSpikePlugin']`. The file needs its line `c.Plugins.dirs = [...]` too, which Phy writes itself.

Select a cluster and press Alt+C, then enter a percentage and, if you like, a mode (`10` or `10 neighbors`). Those spikes move to a new cluster; Ctrl+Z puts them back. Alt+M says whether the cluster looks like two cells. The plugin needs the raw data named in `params.py`; without them it uses `pc_features.npy` and the neighbors mode only.

# Project Documentation
[![gebaSpike: Tutorial](https://geba.s3.amazonaws.com/media/projects/gebaspike-python-spike-sorting-software-tintaxona-data/geba_title.png)](https://www.youtube.com/watch?v=QBGdaNWtnZg)


- [Installation](https://geba.technology/project/gebaspike-python-spike-sorting-software-tintaxona-data)
- [User Guide](https://geba.technology/project/gebaspike-python-spike-sorting-software-tintaxona-data-gebaspike-user-guide)

# Authors
* **Geoff Barrett** - [Geoff’s GitHub](https://github.com/GeoffBarrett)

# License

This project is licensed under the GNU  General  Public  License - see the [LICENSE.md](../master/LICENSE) file for details
