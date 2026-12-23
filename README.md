# Alvium-camera-beam-profiler
ALVIUM BEAM PROFILER - starter project
For the Allied Vision Alvium 1800 U-501 NIR monochrome camera, Windows.

This is a new, simplified implementation of the original repository's general
workflow, not a line-by-line patch of the original Qt project. It uses Tkinter
instead of PyQt5. It does not need OpenCV, cb.png or cv2_enumerate_cameras.
All files must stay in the same extracted folder.

1. Open the extracted folder in VS Code (File > Open Folder).
2. Choose a Python interpreter (Python 3.10+; 64-bit recommended for Windows).
3. Open a terminal in the folder and run:

   python -m pip install -r requirements.txt

4. If using Vimba X already, verify its matching VmbPy package:
   python -c "import vmbpy; print('VmbPy import successful')"

   If the import fails, install the matching VmbPy wheel included in your
   installed Vimba X SDK. The SDK, USB transport layer and driver are also
   required. The official instructions are here:
   https://docs.alliedvision.com/vimba_x/pythonAPIManual.html

5. Test without physical hardware:
   python beam_profiler_gui.py

   The default source is Simulation. Press Start. The image is generated in
   software and all saved records are marked Simulation. Simulated images
   use a reduced 640 x 480 array for responsiveness.

6. With the beam blocked, verify the real camera appears:
   python camera.py

   This lists models and IDs but does not acquire images. If it reports no
   camera, check Vimba X Viewer, your cable and device driver. Shut Viewer
   before attempting Python camera acquisition.

7. Native physical camera mode:
   In Vimba X Viewer verify 2592 x 1944, no binning/decimation, monochrome
   model and Mono10 support, then close Viewer. Select Alvium in the GUI.
   Enter the camera ID if more than one matching U-501 is connected.
   Press Start only with the beam blocked or verified safe optical attenuation.
   The code sets unpacked Mono10, disables automatic exposure/gain if the
   features exist, and starts at the allowed minimum exposure. Exposure is
   entered in microseconds. No automatic exposure increase is implemented.
   If the camera rejects a feature, the error appears and acquisition closes.

   IMPORTANT: A short electronic exposure or a zero saturated-pixel count
   does NOT establish a safe optical irradiance. Confirm attenuation with
   your lab procedure and sensor protection guidance, before unblocking.

8. Analysis:
   Set the circular ROI center and radius in sensor pixels. The program
   calculates intensity-weighted centroid and D4sigma along sensor x/y.
   Capture a dark frame with the laser blocked at the same exposure and
   gain. It is only applied to matching settings and image dimensions.
   Background subtraction clips negative corrected values at zero; this is
   a simple starter method, not an ISO 11146 validated background method.
   For meaningful D4sigma values, include beam tails and validate results
   against known profiles. Saturated/clipped measurements are unreliable.
   Integrated intensity is digital counts, NOT calibrated optical power.

9. Saving:
   Save snapshot creates a folder under saves containing original 16-bit TIFF
   storage with unmodified 10-bit counts, measurement CSV and a plot PNG.
   If present, a corresponding dark frame is also saved. Logging records
   displayed measurements, not every acquired hardware frame.

FILES
  camera.py            Physical camera detection, open, read, exposure, close
  analysis.py          Camera-independent second moments and simulated beam
  beam_profiler_gui.py Live/simulation display, thread, ROI, settings, saving
  requirements.txt     Non-camera Python dependencies
  test_analysis.py     Numerical tests using generated data

DESIGN AND LIMITS
  Based on the concepts in the open-source project:
  https://github.com/laser-cameras/Laser-beam-profiler-camera
  Camera API references: Allied Vision Vimba X Python documentation.
  This is a starter prototype. No hardware testing was possible here.
  Mono10 data are required to be unsigned and right aligned (0..1023); this
  is verified by checking array type, shape and range. Verify encoding
  against Vimba X Viewer before using quantitative measurements.
  No optical power calibration, Gaussian fitting or M-squared is included.
  The code uses synchronous capture in a separate thread. It is not a
  high-frame-rate or production acquisition system.
