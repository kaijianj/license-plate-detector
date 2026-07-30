from skimage import measure
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import licensecode

label_image = measure.label(licensecode.binary_car_image)
plate_dimensions = (0.04*label_image.shape[0], 0.3*label_image.shape[0], 0.15*label_image.shape[1], 0.6*label_image.shape[1])
min_height, max_height, min_width, max_width = plate_dimensions
plate_objects_cordinates = []
plate_like_objects = []
fig,(ax1) = plt.subplots(1)
ax1.imshow(licensecode.gray_car_image, cmap="gray")

for region in regionprops(label_image):
    if region.area < 50:
        continue

    minRow, minCol, maxRow, maxCol = region.bbox
    region_height = maxRow - minRow
    region_width = maxCol - minCol
    # ensuring that the region identified satisfies the condition of a typical license plate
    if region_height >= min_height and region_height <= max_height and region_width >= min_width and region_width <= max_width and region_width > region_height:
        plate_like_objects.append(licensecode.binary_car_image[minRow:maxRow,
                                  minCol:maxCol])
        plate_objects_cordinates.append((minRow, minCol,
                                              maxRow, maxCol))
        rectBorder = patches.Rectangle((minCol, minRow), maxCol-minCol, maxRow-minRow, edgecolor="red", linewidth=2, fill=False)
        ax1.add_patch(rectBorder)

plt.show()

print(f"Found {len(plate_like_objects)} plate-like regions")
for coords in plate_objects_cordinates:
    print(coords)
