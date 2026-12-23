from graph.state import AgentState


def route_next(state: AgentState) -> str:
    route = state.get("route", [])
    index = int(state.get("route_index", 0))
    if index >= len(route):
        return "validate"
    return route[index]
