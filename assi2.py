import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("img/test1.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

lap = cv2.Laplacian(blur, cv2.CV_64F)

lap_abs = np.abs(lap)
lap_abs = lap_abs / lap_abs.max()

edges = np.zeros(lap.shape, dtype=np.uint8)
alpha = 0.7
sharp = gray - alpha * lap
sharp = np.clip(sharp, 0, 255).astype(np.uint8)

plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original")

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")

plt.subplot(2, 2, 3)
plt.imshow(lap_abs, cmap="gray")
plt.title("Laplacian")


plt.tight_layout()
plt.show()

