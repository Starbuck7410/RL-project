RUN    ?= uv run
SCRIPT ?= doom.py
WAD    ?= DOOM.WAD
MAPS   ?= E1M1 E1M2 E1M3
STEPS  ?= 10000000
ENVS   ?= 4
MODEL  ?=

MODEL_FLAG = $(if $(MODEL),--model $(MODEL),)

.PHONY: train train-all train-bundled play play-all clean

train:
	$(RUN) $(SCRIPT) --wad $(WAD) --maps $(MAPS) --steps $(STEPS) --envs $(ENVS)

train-all:
	$(RUN) $(SCRIPT) --wad $(WAD) --all-maps --no-secrets --steps $(STEPS) --envs $(ENVS)

train-bundled:
	$(RUN) $(SCRIPT) --bundled --all-maps --steps $(STEPS) --envs $(ENVS)

play:
	$(RUN) $(SCRIPT) --wad $(WAD) --maps $(MAPS) --mode play $(MODEL_FLAG)

play-all:
	$(RUN) $(SCRIPT) --wad $(WAD) --all-maps --no-secrets --mode play $(MODEL_FLAG)

clean:
	rm -f doom_lstm_checkpoints/*.zip