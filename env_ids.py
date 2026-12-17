metaworld_mt_50 = {
    "hammer-v2": 0,
    "bin-picking-v2": 1,
    "assembly-v2": 2,
    "disassemble-v2": 3,
    "basketball-v2": 4,
    "button-press-topdown-v2": 5,
    "button-press-topdown-wall-v2": 6,
    "button-press-v2": 7,
    "button-press-wall-v2": 8,
    "coffee-button-v2": 9,
    "box-close-v2": 10,
    "dial-turn-v2": 11,
    "door-close-v2": 12,
    "door-open-v2": 13,
    "door-lock-v2": 14,
    "door-unlock-v2": 15,
    "coffee-push-v2": 16,
    "coffee-pull-v2": 17,
    "drawer-close-v2": 18,
    "drawer-open-v2": 19,
    "faucet-close-v2": 20,
    "faucet-open-v2": 21,
    "handle-press-side-v2": 22,
    "handle-press-v2": 23,
    "handle-pull-side-v2": 24,
    "lever-pull-v2": 25,
    "peg-insert-side-v2": 26,
    "hand-insert-v2": 27,
    "handle-pull-v2": 28,
    "pick-place-v2": 29,
    "pick-place-wall-v2": 30,
    "reach-v2": 31,
    "pick-out-of-hole-v2": 32,
    "plate-slide-v2": 33,
    "plate-slide-side-v2": 34,
    "plate-slide-back-v2": 35,
    "plate-slide-back-side-v2": 36,
    "push-v2": 37,
    "push-back-v2": 38,
    "peg-unplug-side-v2": 39,
    "soccer-v2": 40,
    "stick-push-v2": 41,
    "stick-pull-v2": 42,
    "reach-wall-v2": 43,
    "sweep-into-v2": 44,
    "push-wall-v2": 45,
    "window-open-v2": 46,
    "window-close-v2": 47,
    "shelf-place-v2": 48,
    "sweep-v2": 49,
}

metaworld_mt_10 = {
    "push-v2": 0,
    "push-wall-v2": 1,
    "push-back-v2": 2,
    "hammer-v2": 3,
    "stick-pull-v2": 4,
    "handle-press-side-v2": 5,
    "faucet-close-v2": 6,
    "peg-unplug-side-v2": 7,
    "window-close-v2": 8,
    "shelf-place-v2": 9,
}

metaworld_mt_10_instructions = {
    "push-v2": "push the object to the target location with controlled force and minimal deviation.",
    "push-wall-v2": "push the object against the wall with precise alignment and stable contact.",
    "push-back-v2": "push the object back to the designated position with accurate termination.",
    "hammer-v2": "strike the target with the hammer using dynamic, coordinated swings.",
    "stick-pull-v2": "pull the stick to the required position with steady, rhythmic motion.",
    "handle-press-side-v2": "press the side handle down to the specified depth with precise control.",
    "faucet-close-v2": "turn the faucet handle to close the valve completely with smooth rotation.",
    "peg-unplug-side-v2": "unplug the peg from the side socket with careful alignment and minimal force.",
    "window-close-v2": "slide the window shut to the closed position with stable, fluid motion.",
    "shelf-place-v2": "place the object onto the shelf with precise positioning and secure placement."
}

carla_env_name2id = {
    "highway": 0,
    "ghost_static": 1,
    "shelter_car": 2,
}

cross_domain_2d_carla_env_name2id = {
    "finger_spin": 0,
    "finger_turn_easy": 1,
    "finger_turn_hard": 2,
    "reacher_easy": 3,
    "reacher_hard": 4,
    "point_mass_easy": 5,
    "point_mass_hard": 6,
    "highway": 100,
    "ghost_static": 101,
    "shelter_car": 102,
}

walker_env_name2id = {
    "stand": 0,
    "walk": 1,
    "run": 2,
}

walker_INSTRUCTIONS = {
    "stand": "maintain upright balance with minimal motion.",
    "walk": "move forward with stable, rhythmic steps.",
    "run": "advance quickly with dynamic, coordinated motion."
}

mixed_2d_env_name2id = {
    "finger_spin": 0,
    "finger_turn_easy": 1,
    "finger_turn_hard": 2,
    "reacher_easy": 3,
    "reacher_hard": 4,
    "point_mass_easy": 5,
    "point_mass_hard": 6,
}

mixed_2d_INSTRUCTIONS = {
    "finger_spin": "spin the finger-driven rotor rapidly and smoothly while maintaining stable control.",
    "finger_turn_easy": "rotate the finger mechanism to place the spinner tip on the easy target accurately.",
    "finger_turn_hard": "rotate the finger mechanism to place the spinner tip on the hard target precisely.",
    "reacher_easy": "move the two-joint arm to reach the easy target quickly and accurately.",
    "reacher_hard": "move the two-joint arm to reach the hard target with precise final alignment.",
    "point_mass_easy": "guide the point mass to the easy target with smooth, direct motion.",
    "point_mass_hard": "guide the point mass to the hard target with careful, precise motion through the maze.",
}

manipulator_env_name2id = {
    "bring_ball": 0,
    "bring_peg": 1,
    "insert_ball": 2,
    "insert_peg": 3,
}

manipulator_INSTRUCTIONS = {
    "bring_ball": "Move the ball from its starting position to the target location.",
    "insert_ball": "Place the ball into the cylindrical hole precisely.",
    "bring_peg": "Guide the peg from its initial position to the target location.",
    "insert_peg": "Align and insert the peg into the corresponding hole.",
}

quadruped_env_name2id = {
    "walk": 0,
    "run": 1,
    "escape": 2,
    "fetch": 3,
}

quadruped_INSTRUCTIONS = {
    "walk": "traverse steadily with a balanced, four-beat gait.",
    "run": "gallop forward with maximum sustainable speed and coordination.",
    "escape": "flee from the origin point with urgent, evasive maneuvers.",
    "fetch": "locate the target object and carry it back to the start zone."
}

# atari_env_name2id = {
#     "adventure": 0,
#     "air_raid": 1,
#     "alien": 2,
#     "amidar": 3,
#     "assault": 4,
#     "asterix": 5,
#     "asteroids": 6,
#     "atlantis": 7,
#     "bank_heist": 8,
#     "battle_zone": 9,
#     "beam_rider": 10,
#     "berzerk": 11,
#     "bowling": 12,
#     "boxing": 13,
#     "breakout": 14,
#     "carnival": 15,
#     "centipede": 16,
#     "chopper_command": 17,
#     "crazy_climber": 18,
#     "defender": 19,
#     "demon_attack": 20,
#     "double_dunk": 21,
#     "elevator_action": 22,
#     "enduro": 23,
#     "fishing_derby": 24,
#     "freeway": 25,
#     "frostbite": 26,
#     "gopher": 27,
#     "gravitar": 28,
#     "hero": 29,
#     "ice_hockey": 30,
#     "jamesbond": 31,
#     "journey_escape": 32,
#     "kaboom": 33,
#     "kangaroo": 34,
#     "krull": 35,
#     "kung_fu_master": 36,
#     "montezuma_revenge": 37,
#     "ms_pacman": 38,
#     "name_this_game": 39,
#     "phoenix": 40,
#     "pitfall": 41,
#     "pong": 42,
#     "pooyan": 43,
#     "private_eye": 44,
#     "qbert": 45,
#     "riverraid": 46,
#     "road_runner": 47,
#     "robotank": 48,
#     "seaquest": 49,
#     "skiing": 50,
#     "solaris": 51,
#     "space_invaders": 52,
#     "star_gunner": 53,
#     "tennis": 54,
#     "time_pilot": 55,
#     "tutankham": 56,
#     "up_n_down": 57,
#     "venture": 58,
#     "video_pinball": 59,
#     "wizard_of_wor": 60,
#     "yars_revenge": 61,
#     "zaxxon": 62
# }
atari_env_name2id = {
    "enduro": 0,
    "freeway": 1,
    "road_runner": 2
}

atari_freeway_env_name2id = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7
}

atari_freeway_INSTRUCTIONS = {
    "0": "Cross the freeway by avoiding cars moving at standard speed.",
    "1": "Navigate through the freeway with faster-moving cars requiring precise timing.",
    "2": "Avoid an increased density of cars while crossing the road.",
    "3": "Cross the freeway with fewer cars, reducing the difficulty of obstacle avoidance.",
    "4": "Avoid both regular cars and larger trucks while navigating the freeway.",
    "5": "Cross a wider road with more space between lanes for safer passage.",
    "6": "Cross a narrower road with tighter spacing between cars, demanding sharper reactions.",
    "7": "Reach the destination within the time limit to successfully cross the freeway."
}

MT50_INSTRUCTIONS = {
    "reach-v2": "Reach a goal position. Randomize the goal positions.",
    "push-v2": "Push the puck to a goal. Randomize puck and goal positions.",
    "pick-place-v2": "Pick and place a puck to a goal. Randomize puck and goal positions.",
    "door-open-v2": "Open a door with a revolving joint. Randomize door positions.",
    "drawer-open-v2": "Open a drawer. Randomize drawer positions.",
    "drawer-close-v2": "Push and close a drawer. Randomize the drawer positions.",
    "button-press-topdown-v2": "Press a button from the top. Randomize button positions.",
    "peg-insert-side-v2": "Insert a peg sideways. Randomize peg and goal positions.",
    "window-open-v2": "Push and open a window. Randomize window positions.",
    "window-close-v2": "Push and close a window. Randomize window positions.",
    "door-close-v2": "Close a door with a revolving joint. Randomize door positions.",
    "reach-wall-v2": "Bypass a wall and reach a goal. Randomize goal positions.",
    "pick-place-wall-v2": "Pick a puck, bypass a wall and place the puck. Randomize puck and goal positions.",
    "push-wall-v2": "Bypass a wall and push a puck to a goal. Randomize puck and goal positions.",
    "button-press-v2": "Press a button. Randomize button positions.",
    "button-press-topdown-wall-v2": "Bypass a wall and press a button from the top. Randomize button positions.",
    "button-press-wall-v2": "Bypass a wall and press a button. Randomize the button positions.",
    "peg-unplug-side-v2": "Unplug a peg sideways. Randomize peg positions.",
    "disassemble-v2": "Pick a nut out of the peg. Randomize the nut positions.",
    "hammer-v2": "Hammer a screw on the wall. Randomize the hammer and the screw positions.",
    "plate-slide-v2": "Get a plate from the cabinet. Randomize plate and cabinet positions.",
    "plate-slide-side-v2": "Get a plate from the cabinet sideways. Randomize plate and cabinet positions.",
    "plate-slide-back-v2": "Slide a plate into a cabinet. Randomize the plate and cabinet positions.",
    "plate-slide-back-side-v2": "Slide a plate into a cabinet sideways. Randomize the plate and cabinet positions.",
    "handle-press-v2": "Press a handle down. Randomize the handle positions.",
    "handle-pull-v2": "Pull a handle up. Randomize the handle positions.",
    "handle-press-side-v2": "Press a handle down sideways. Randomize the handle positions.",
    "handle-pull-side-v2": "Pull a handle up sideways. Randomize the handle positions.",
    "stick-push-v2": "Grasp a stick and push a box using the stick. Randomize stick positions.",
    "stick-pull-v2": "Grasp a stick and pull a box with the stick. Randomize stick positions.",
    "basketball-v2": "Dunk the basketball into the basket. Randomize basketball and basket positions.",
    "soccer-v2": "Kick a soccer ball into the goal. Randomize the soccer ball and goal positions.",
    "faucet-open-v2": "Rotate the faucet counter-clockwise. Randomize faucet positions.",
    "faucet-close-v2": "Rotate the faucet clockwise. Randomize faucet positions.",
    "coffee-push-v2": "Push a mug under a coffee machine. Randomize the mug and the machine positions.",
    "coffee-pull-v2": "Pull a mug from a coffee machine. Randomize the mug and the machine positions.",
    "coffee-button-v2": "Push a button on the coffee machine. Randomize the position of the coffee machine.",
    "sweep-v2": "Sweep a puck off the table. Randomize puck positions.",
    "sweep-into-v2": "Sweep a puck into a hole. Randomize puck positions.",
    "pick-out-of-hole-v2": "Pick up a puck from a hole. Randomize puck and goal positions.",
    "assembly-v2": "Pick up a nut and place it onto a peg. Randomize nut and peg positions.",
    "shelf-place-v2": "Pick and place a puck onto a shelf. Randomize puck and shelf positions.",
    "push-back-v2": "Pull a puck to a goal. Randomize puck and goal positions.",
    "lever-pull-v2": "Pull a lever down 90 degrees. Randomize lever positions.",
    "dial-turn-v2": "Rotate a dial 180 degrees. Randomize dial positions.",
    "bin-picking-v2": "Grasp the puck from one bin and place it into another bin. Randomize puck positions.",
    "box-close-v2": "Grasp the cover and close the box with it. Randomize the cover and box positions.",
    "hand-insert-v2": "Insert the gripper into a hole.",
    "door-lock-v2": "Lock the door by rotating the lock clockwise. Randomize door positions.",
    "door-unlock-v2": "Unlock the door by rotating the lock counter-clockwise. Randomize door positions."
}

MT10_INSTRUCTIONS = {
    "reach-v2": "Reach a goal position. Randomize the goal positions.",
    "push-v2": "Push the puck to a goal. Randomize puck and goal positions.",
    "pick-place-v2": "Pick and place a puck to a goal. Randomize puck and goal positions.",
    "door-open-v2": "Open a door with a revolving joint. Randomize door positions.",
    "drawer-open-v2": "Open a drawer. Randomize drawer positions.",
    "drawer-close-v2": "Push and close a drawer. Randomize the drawer positions.",
    "button-press-topdown-v2": "Press a button from the top. Randomize button positions.",
    "peg-insert-side-v2": "Insert a peg sideways. Randomize peg and goal positions.",
    "window-open-v2": "Push and open a window. Randomize window positions.",
    "window-close-v2": "Push and close a window. Randomize window positions."
}
