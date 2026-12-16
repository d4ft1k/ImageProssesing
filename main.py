import cv2 as cv
import numpy as np

img = cv.imread("input/cube.jpg")

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

_, binary = cv.threshold(
    gray, 50, 255, cv.THRESH_BINARY
)

edges = cv.Canny(gray, 50, 200, apertureSize=3)
size = min(gray.shape)

lines = cv.HoughLinesP(
    edges,
    1,
    np.pi / 360,
    threshold=int(size * 0.08),
    minLineLength=int(size * 0.15),
    maxLineGap=int(size * 0.1)
)
result = img.copy()

eps = 12
eps_line = 10

points = []
centers = []
vertices = []

for x1, y1, x2, y2 in lines:
    points.append(np.array([x1, y1]))
    points.append(np.array([x2, y2]))

while len(points) > 0:
    group = [points.pop()]

    for p in group:
        for i in range(len(points) - 1, -1, -1):

            if np.linalg.norm(p - points[i]) < eps:
                group.append(points.pop(i))

    center = np.mean(group, axis=0)
    centers.append(center)

for p in centers:
    vectors = []

    for x1, y1, x2, y2 in lines:
        a = np.array([x1, y1])
        b = np.array([x2, y2])
        v = b - a
        if np.linalg.norm(v) == 0:
            continue
        t = np.dot(p - a, v) / np.dot(v, v)
        t = np.clip(t, 0, 1)
        nearest = a + t * v
        if np.linalg.norm(p - nearest) < eps_line:
            vectors.append(v)

    angles = []

    for v in vectors:
        angle = np.degrees(np.arctan2(v[1], v[0])) % 180
        unique = True
        for a in angles:
            diff = abs(angle - a)

            if min(diff, 180 - diff) < 10:
                unique = False
                break
        if unique:
            angles.append(angle)
    if len(angles) == 3:
        vertices.append(np.round(p).astype(int))



kernel = np.ones((7, 7))
mask = cv.dilate(edges, kernel)

cube_edges = []

for i in range(len(vertices)):
    for j in range(i + 1, len(vertices)):

        a = vertices[i]
        b = vertices[j]

        points = np.linspace(a, b, 100)
        points = np.round(points).astype(int)

        x = points[:, 0]
        y = points[:, 1]

        if np.mean(mask[y, x] > 0) > 0.8:
            cube_edges.append((a, b))

for a, b in cube_edges:
    cv.line(result, tuple(a), tuple(b), (0, 255, 0), 2)

for x, y in vertices:
    cv.circle(result, (x, y), 5, (0, 0, 255), -1)

cv.imshow("Cube", result)
cv.waitKey(0)
