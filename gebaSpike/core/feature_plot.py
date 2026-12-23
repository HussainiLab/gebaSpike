from .feature_functions import CreateFeatures
from .plot_utils import get_spike_colors
import numpy as np

feature_name_map = {
    # 'PC1': 'WavePCX!1',
    # 'PC2': 'WavePCX!2',
    # 'PC3': 'WavePCX!3',
    # 'PC4': 'WavePCX!4',
    'PC1': 'WavePCX_scikit!1',
    'PC2': 'WavePCX_scikit!2',
    'PC3': 'WavePCX_scikit!3',
    'PC4': 'WavePCX_scikit!4',
    'Energy': 'Energy',
    'Amplitude': 'Amplitude',
    'Peak': 'Peak',
    'Peak Time': 'PeakTime',
    'Trough': 'Trough',
    'Trough Time': 'TroughTime',
}


def load_features(self):
    """
    This functionn will calculate the features that the user has chosen in the Main Window and save it in the
    self.feature_data dictionary

    :param self:
    :return:
    """

    for feature in [self.x_axis_cb.currentText(), self.y_axis_cb.currentText(), self.z_axis_cb.currentText()]:

        if feature == 'None':
            continue

        feature_function = feature_name_map[feature]

        if self.feature_data is None:
            self.feature_data = {}

        if feature not in self.feature_data.keys():
            self.feature_data[feature] = CreateFeatures(self.tetrode_data, featuresToCalculate=[feature_function])


def plot_features(self):
    """
    This function will take the feature list from the Main Window and plot the data onto the self.feature_win
    window.

    :param self: the main window object
    :return: None
    """

    feature_list = [self.x_axis_cb.currentText(), self.y_axis_cb.currentText(), self.z_axis_cb.currentText()]

    feature_list = [feature for feature in feature_list if feature != 'None']

    if len(feature_list) < 2:
        self.feature_win.clear()
        return

    if self.spike_colors is None:
        get_spike_colors(self)

    # the panel shows one channel, the last one, as it always has
    channel = self.n_channels - 1
    data = np.column_stack([self.feature_data[feature][:, channel] for feature in feature_list])

    self.feature_win.set_data(data, self.spike_colors, feature_list)
