CC        := gcc
LIB_PATHS := 
INCLUDES  := include/

SRCS      := $(wildcard src/*)
OBJS      := $($(SRCS):.c=.o)
$(warning $(OBJS))
LIBS      := -lm

CFLAGS    := -Wall -Werror -Wextra -fsanitize=address,undefined\
             $(addprefix -I, $(INCLUDES)) -g

LFLGAS    :=  $(addprefix -L, $(LIB_PATHS)) $(LIBS)

all: $(OBJS)
	$(CC) $< -o app  $(LFLGAS)

%.o: %.c
	$(CC) -c $< -o $@ $(CFLAGS)

.PHONY: clean debug run

debug: all
	gdb ./app

run: all
	./app

clean:
	rm ./app
