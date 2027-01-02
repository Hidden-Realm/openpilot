"""PINE, the Perception-Integrated Navigation Environment.

What the comma's cameras see and what the map knows, merged into one picture of the road and drawn on the car screen.
It only draws: nothing here steers or brakes. One thing it sees is read elsewhere: a vehicle beside us holds back a lane change that would begin by
itself (beside.py).

    sense/       finds vehicles, people, lights and lane paint in the camera pictures, and matches the map to them
    rear/        what a computer with a camera on the trunk tells the comma (tools/pine_rear is its program)
    memory, world, mapped, lines   keep one steady road out of all of that
    renderer, gl, scene            draw it
    view, button, badge, settings  put it on the car screen, and take it off again when driving needs the comma

The map data itself is fetched and stored by ``openpilot/starpilot/navigation`` (``navtilesd``, ``road_detail``, ``state_roads``).
"""

NAME = "PINE"
FULL_NAME = "Perception-Integrated Navigation Environment"
RELEASE = "Public Alpha 1"
