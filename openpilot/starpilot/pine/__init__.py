"""PINE, the Perception-Integrated Navigation Environment.

What the comma's cameras see and what the map knows, merged into one picture of the road and drawn on the car screen.
It only draws: nothing here steers, brakes or is read by anything that does.

    sense/       finds vehicles, people, lights and lane paint in the camera pictures, and matches the map to them
    memory, world, mapped, lines   keep one steady road out of all of that
    renderer, gl, scene            draw it
    view, button, badge, settings  put it on the car screen, and take it off again when driving needs the comma

The map data itself is fetched and stored by ``openpilot/starpilot/navigation`` (``navtilesd``, ``road_detail``, ``state_roads``).
"""

NAME = "PINE"
FULL_NAME = "Perception-Integrated Navigation Environment"
RELEASE = "Public Alpha 1"
