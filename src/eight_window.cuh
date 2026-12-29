#pragma once

// Eight chunks share the same tile arithmetic and scatter as six. Only
// the list capacity and dispatch counts differ. Use the caller's stream for graph capture.
namespace eight_window {
using G = RouteGroups<2048>;
#include "window_products.inl"
}
