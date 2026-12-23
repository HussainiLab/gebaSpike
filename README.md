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

It writes a new `_cleaned.cut` file and a report, never changes the input files, and flags clusters that look like two cells instead of cutting them. The percentage is your choice: check the result in the GUI.

# Project Documentation
[![gebaSpike: Tutorial](https://geba.s3.amazonaws.com/media/projects/gebaspike-python-spike-sorting-software-tintaxona-data/geba_title.png)](https://www.youtube.com/watch?v=QBGdaNWtnZg)


- [Installation](https://geba.technology/project/gebaspike-python-spike-sorting-software-tintaxona-data)
- [User Guide](https://geba.technology/project/gebaspike-python-spike-sorting-software-tintaxona-data-gebaspike-user-guide)

# Authors
* **Geoff Barrett** - [Geoff’s GitHub](https://github.com/GeoffBarrett)

# License

This project is licensed under the GNU  General  Public  License - see the [LICENSE.md](../master/LICENSE) file for details
