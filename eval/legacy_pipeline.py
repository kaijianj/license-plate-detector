"""The legacy Otsu + CCA + CCA + SVM pipeline (legacy/licensecode.py, ccacode.py,
charactersegmentation.py, predict.py), refactored into callable functions so it can
run unattended over a batch of images for evaluation. The thresholds and algorithm
logic are unchanged from the original files -- only the interactive plt.show() calls
and hardcoded single-image/hardcoded-index assumptions are removed, since the original
scripts were written to be run once, by hand, on one demo image (car.jpg) and are not
directly batchable as-is.

One necessary generalization: the original charactersegmentation.py hardcoded
`ccacode.plate_like_objects[2]` -- i.e. a human picked which CCA candidate region
was actually the plate for that one demo image. For unattended batch evaluation there's
no human in the loop, so this picks the candidate that yields the most valid segmented
characters (a reasonable stand-in, since the original code had no principled selection
rule at all for this).
"""

import joblib
import numpy as np
from skimage import measure
from skimage.filters import threshold_otsu
from skimage.io import imread
from skimage.measure import regionprops
from skimage.transform import resize

MODEL_PATH = None  # set by caller


def find_plate_candidates(gray_image):
    threshold_value = threshold_otsu(gray_image)
    binary_image = gray_image > threshold_value

    label_image = measure.label(binary_image)
    plate_dimensions = (
        0.04 * label_image.shape[0], 0.3 * label_image.shape[0],
        0.15 * label_image.shape[1], 0.6 * label_image.shape[1],
    )
    min_height, max_height, min_width, max_width = plate_dimensions

    candidates = []
    for region in regionprops(label_image):
        if region.area < 50:
            continue
        minRow, minCol, maxRow, maxCol = region.bbox
        region_height = maxRow - minRow
        region_width = maxCol - minCol
        if (min_height <= region_height <= max_height and min_width <= region_width <= max_width
                and region_width > region_height):
            candidates.append(binary_image[minRow:maxRow, minCol:maxCol])
    return candidates


def segment_characters(plate_like_object):
    license_plate = np.invert(plate_like_object)
    labelled_plate = measure.label(license_plate)
    character_dimensions = (
        0.35 * license_plate.shape[0], 0.60 * license_plate.shape[0],
        0.05 * license_plate.shape[1], 0.15 * license_plate.shape[1],
    )
    min_height, max_height, min_width, max_width = character_dimensions

    characters = []
    column_list = []
    for regions in regionprops(labelled_plate):
        y0, x0, y1, x1 = regions.bbox
        region_height = y1 - y0
        region_width = x1 - x0
        if min_height < region_height < max_height and min_width < region_width < max_width:
            roi = license_plate[y0:y1, x0:x1]
            resized_char = resize(roi, (20, 20))
            characters.append(resized_char)
            column_list.append(x0)
    return characters, column_list


def predict_plate_string(characters, column_list, model):
    if not characters:
        return ""
    classification_result = []
    for each_character in characters:
        each_character = each_character.reshape(1, -1)
        result = model.predict(each_character)
        classification_result.append(result[0])

    column_list_copy = column_list[:]
    sorted_columns = sorted(column_list)
    rightplate_string = ""
    for each in sorted_columns:
        rightplate_string += classification_result[column_list_copy.index(each)]
    return rightplate_string


def run_pipeline(image_path, model):
    """Returns (plate_string, num_plate_candidates_found, num_characters_segmented)."""
    gray_image = imread(image_path, as_gray=True) * 255
    candidates = find_plate_candidates(gray_image)

    if not candidates:
        return "", 0, 0

    best_string, best_chars = "", 0
    for candidate in candidates:
        characters, column_list = segment_characters(candidate)
        if len(characters) > best_chars:
            plate_string = predict_plate_string(characters, column_list, model)
            best_string, best_chars = plate_string, len(characters)

    return best_string, len(candidates), best_chars


def load_model(model_path):
    return joblib.load(model_path)
