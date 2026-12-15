# Wheatley

Wheatley learns policies with reinforcement learning to solve combinatorial planning and scheduling problems, possibly under uncertainty. It hosts several problem families that share one learning stack.

## Language

### Core

**Domain**:
A problem family Wheatley can learn to solve, with its own kind of **Problem** and its own environment, such as `psp` or `maze`.
_Avoid_: flavor, problem type; using "domain" for a package that groups several **Domains** (`pp` is such a package)

**Problem**:
One instance of a **Domain** to be solved, such as a single RCPSP or a single maze.
_Avoid_: instance, pb, psp (for a single problem), description

**ProblemSet**:
The training and test **Problems** used in one run.
_Avoid_: Description, train_psps / train_pbs

**Agent**:
The learned policy that chooses actions in a **Domain**'s environment.
_Avoid_: model, policy (as a class name); "agent" for an entity moving in a maze (that is a **Mobile**)

### Path planning

**Mobile**:
An entity that moves through a maze in a path-planning **Problem**.
_Avoid_: agent, robot, vehicle

**Mobile type**:
The movement abilities of a **Mobile**, such as how many walls it may break.
_Avoid_: agent type

**Decision mode**:
What one decision of the **Agent** sets in a path-planning **Problem**: a single move of a **Mobile** (*Step*), a whole path (*Path*), adding a waypoint (*Waypoint*), or adding or removing a waypoint to refine an existing plan (*Refinement*).
_Avoid_: nonchrono, chrono, wp, wpr
