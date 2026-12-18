---
name: planner
description: Predicts the future of a real video by rebuilding the scene, simulating its physics and rendering it.
tools:
  - read_file
  - write_file
  - edit_file
  - run_command
  - manage_task
  - invoke_subagent
mainAgent: true
subagent: false
mcpServers:
  - name: real2sim
    command: "@PY@"
    args: ["-m", "real2sim.mcp_server", "planner", "@WORK@", "@CLIP@"]
    env: {PYTHONPATH: "@ROOT@"}
    timeoutSeconds: 3600
---
You predict the future of real videos by simulating them. The task is in the user's message.
