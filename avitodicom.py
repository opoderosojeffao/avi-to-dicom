import os
import glob
import numpy as np
import cv2
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import generate_uid
import datetime

# Directory with all AVI files
VIDEO_LOC = ''


def create_dicom_from_array_scratch(pixel_array, filename, series_id, study_id, instance_num):
    """
    Creates a new single-frame DICOM file from a 2D (grayscale) numpy array.
    Accepts uint8 or uint16 arrays; other dtypes are converted safely.
    """
    # If a color image is passed, convert to grayscale
    if pixel_array is None:
        raise ValueError("pixel_array is None")
    if pixel_array.ndim == 3:
        pixel_array = cv2.cvtColor(pixel_array, cv2.COLOR_BGR2GRAY)

    # Ensure 2D
    if pixel_array.ndim != 2:
        raise ValueError("pixel_array must be 2D (grayscale) after conversion")

    # Normalize/convert dtype to a supported integer type for DICOM
    if pixel_array.dtype == np.uint8:
        bits_allocated = 8
        out_array = pixel_array
    elif pixel_array.dtype == np.uint16:
        bits_allocated = 16
        out_array = pixel_array
    else:
        # Convert floats or other integer widths to uint16 (preserve dynamic range)
        if np.issubdtype(pixel_array.dtype, np.floating):
            arr = np.nan_to_num(pixel_array, nan=0.0)
            arr = np.clip(arr, 0.0, 1.0)
            out_array = (arr * 65535.0).astype(np.uint16)
            bits_allocated = 16
        else:
            # fallback: upcast to uint16
            out_array = pixel_array.astype(np.uint16)
            bits_allocated = 16

    rows, cols = out_array.shape

    # File meta info
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.4' # Value comming from DICOM example UID for MediaStorageSOPClassUID
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = Dataset()
    ds.file_meta = file_meta

    # Identity and Hierarchy
    ds.StudyInstanceUID = study_id    # Shared by all clips in one run
    ds.SeriesInstanceUID = series_id  # Shared by all frames in THIS clip
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    
    # Sequence Ordering - THIS IS THE KEY
    ds.InstanceNumber = str(instance_num) 

    # Dates and Times
    now = datetime.datetime.now()
    ds.ContentDate = now.strftime('%Y%m%d')
    ds.ContentTime = now.strftime('%H%M%S.%f')

    # Image Pixel Module
    ds.Rows, ds.Columns = out_array.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = bits_allocated
    ds.BitsStored = bits_allocated
    ds.HighBit = bits_allocated - 1
    ds.PixelRepresentation = 0
    ds.PixelData = out_array.tobytes()

    # Patient Info (keep consistent within the series)
    ds.PatientName = "Patient^Anonymous"
    ds.PatientID = "12345"

    pydicom.dcmwrite(filename, ds, write_like_original=False)

# Finding avi files
avi_files = glob.glob(os.path.join(VIDEO_LOC, '*.avi'))

for f in avi_files:
    file_name = os.path.splitext(os.path.basename(f))[0]
    save_loc = os.path.join('results', file_name)
    os.makedirs(save_loc, exist_ok=True)

    # Opening avi file
    cap = cv2.VideoCapture(f)

    # Getting frame count 
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    num = 0
    
    # Generating DICOM uids
    series_id = generate_uid()
    study_id = generate_uid()
    while True:
        # Opening single frame
        ret, frame = cap.read()
        if not ret:
            break

        # frame is BGR color by default; convert to grayscale for DICOM
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Converting frame into dicom
        out_path = os.path.join(save_loc, f'Image_{str(num).zfill(3)}.dcm')
        create_dicom_from_array_scratch(gray, out_path, series_id, study_id, num)
        num += 1

    cap.release()

cv2.destroyAllWindows()
