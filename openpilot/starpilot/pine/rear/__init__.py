"""PINE's rear camera: a camera on the trunk, read by a Windows computer in the car.

The computer finds cars and lane lines behind the car with the same programs that read the comma's own cameras (``eyes``), and tells the
comma about them over Jetlink's USB cable or Wi-Fi (``protocol``, ``receiver``). The comma draws them in the 3D view and lets no lane
change begin by itself while one of them is next to the car or about to be (``traffic``). The Windows program itself is in
``tools/pine_rear``.
"""
