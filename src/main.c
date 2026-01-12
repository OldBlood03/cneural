#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "raylib.h"
#include "graph.c"

int main (void) {
    graph_t graph = CreateRandomGraph(10);

    const int screen_width = 600;
    const int screen_height = 600;
    const Vector2 origin = {screen_width/2, screen_height/2};

    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(screen_width, screen_height, "Graph");
    SetTargetFPS(120);

    while (!WindowShouldClose()) {
        BeginDrawing(); //BEGIN
            ClearBackground(RAYWHITE);
            MouseDrag(graph);
            DrawGraph(graph, origin);
        EndDrawing(); //END
    }

    DestroyGraph(graph);
    CloseWindow();
    return 0;
}
