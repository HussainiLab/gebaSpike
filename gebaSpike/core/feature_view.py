"""The panel that shows every spike as a point in two or three features (for example PC1, PC2 and PC3).

It is drawn without OpenGL: with some Windows graphics drivers the OpenGL version made gebaSpike stop responding.
"""
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets


class FeatureView(QtWidgets.QWidget):
    """Drag with the left mouse button to rotate, use the wheel to zoom, double click to reset the view."""

    axis_colors = [(255, 0, 0), (0, 255, 0), (80, 80, 255)]

    def __init__(self, point_size=2, parent=None):
        super(FeatureView, self).__init__(parent)
        self.point_size = point_size
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setToolTip('Drag to rotate, scroll to zoom, double click to reset')
        self.last_mouse = None
        self.clear()

    def sizeHint(self):
        return QtCore.QSize(640, 480)

    def clear(self):
        self.points = None
        self.colors = None
        self.names = []
        self.reset_view()

    def reset_view(self):
        self.azimuth, self.elevation, self.zoom = 45., 30., 1.
        self.update()

    def set_data(self, features, colors, names):
        """
        :param features: the features, spikes x 2 or spikes x 3
        :param colors: the color of each spike, spikes x 4 (red, green, blue, opacity) from 0 to 1. Spikes with an
        opacity of 0 are not drawn.
        :param names: the names of the features
        """
        # each axis is scaled to its own range, without letting a few extreme spikes squeeze the others together
        low, high = np.percentile(features, [0.1, 99.9], axis=0)
        span = np.where(high > low, high - low, 1)

        visible = colors[:, 3] > 0
        points = (features[visible] - (low + high) / 2) / span
        self.points = np.zeros((points.shape[0], 3), dtype=np.float32)
        self.points[:, :points.shape[1]] = points

        rgb = np.rint(colors[visible, :3] * 255).astype(np.uint32)
        self.colors = 0xff000000 | (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        self.names = list(names)
        self.update()

    def rotation(self):
        """The directions on the screen (right, up) of the three axes"""
        if len(self.names) == 2:
            return np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
        a, e = np.radians([self.azimuth, self.elevation])
        return np.array([[-np.sin(a), -np.cos(a) * np.sin(e)],
                         [np.cos(a), -np.sin(a) * np.sin(e)],
                         [0, np.cos(e)]], dtype=np.float32)

    def to_pixels(self, points, width, height):
        """Converts positions (points x 3) to pixels (points x 2)"""
        scale = 0.6 * min(width, height) * self.zoom
        screen = np.dot(points, self.rotation()) * np.array([scale, -scale], dtype=np.float32)
        return screen + np.array([width / 2, height / 2], dtype=np.float32)

    def render_points(self, width, height, size):
        image = np.full(width * height, 0xff000000, dtype=np.uint32)
        pixels = self.to_pixels(self.points, width, height)
        inside = np.all((pixels >= 0) & (pixels < [width - size, height - size]), axis=1)
        pixels = pixels[inside].astype(np.intp)
        index, colors = pixels[:, 1] * width + pixels[:, 0], self.colors[inside]
        for row in range(size):
            for col in range(size):
                image[index + row * width + col] = colors
        return image

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtCore.Qt.black)
        if self.points is not None:
            ratio = self.devicePixelRatioF()
            width, height = max(int(self.width() * ratio), 1), max(int(self.height() * ratio), 1)
            buffer = self.render_points(width, height, max(int(round(self.point_size * ratio)), 1))
            image = QtGui.QImage(buffer.tobytes(), width, height, width * 4, QtGui.QImage.Format_RGB32)
            painter.drawImage(self.rect(), image)
            self.draw_axes(painter)
        painter.end()

    def draw_axes(self, painter):
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        n = len(self.names)
        corner = np.zeros(3)
        corner[:n] = -0.5
        ends = np.tile(corner, (n, 1))
        ends[np.arange(n), np.arange(n)] = 0.5
        start = self.to_pixels(corner.reshape(1, 3), self.width(), self.height())[0]
        for name, color, end in zip(self.names, self.axis_colors, self.to_pixels(ends, self.width(), self.height())):
            painter.setPen(QtGui.QPen(QtGui.QColor(*color), 2))
            painter.drawLine(QtCore.QPointF(*map(float, start)), QtCore.QPointF(*map(float, end)))
            painter.setPen(QtCore.Qt.white)
            painter.drawText(QtCore.QPointF(float(end[0]) + 5, float(end[1]) - 5), name)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.last_mouse = event.pos()

    def mouseMoveEvent(self, event):
        if self.last_mouse is not None and event.buttons() & QtCore.Qt.LeftButton:
            moved = event.pos() - self.last_mouse
            self.last_mouse = event.pos()
            self.azimuth -= moved.x() * 0.5
            self.elevation = min(max(self.elevation + moved.y() * 0.5, -90), 90)
            self.update()

    def mouseReleaseEvent(self, event):
        self.last_mouse = None

    def mouseDoubleClickEvent(self, event):
        self.reset_view()

    def wheelEvent(self, event):
        self.zoom = min(max(self.zoom * 1.001 ** event.angleDelta().y(), 0.2), 50)
        self.update()
