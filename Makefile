LIB_PATHS:= /m/home/home6/69/longhuo1/unix/raylib/build/raylib
INCLUDES := /m/home/home6/69/longhuo1/unix/raylib/build/raylib/include

LIBS     := -lraylib -lm

CFLAGS   := -Wall -Werror -Wextra -fanalyzer -fsanitize=address,undefined $(addprefix -I, $(INCLUDES)) -g
LFLGAS   :=  $(addprefix -L, $(LIB_PATHS)) $(LIBS)

all:
	gcc $(CFLAGS) src/main.c -o app $(OBJS) $(LFLGAS)

.PHONY: clean debug run

debug: all
	gdb ./app

run: all
	./app

clean:
	rm ./app
