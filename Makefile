# **************************************************************************** #
#                             multilayer-perceptron                            #
# **************************************************************************** #

# ---------------------------------- C++ ------------------------------------- #

NAME		:= mlp

CXX			:= c++
CXXFLAGS	:= -Wall -Wextra -Werror -std=c++17
# -isystem : pas d'avertissements (donc pas de -Werror) pour le code externe
CPPFLAGS	:= -Iinclude -isystem third_party
DEPFLAGS	:= -MMD -MP

SRC_DIR		:= src
OBJ_DIR		:= obj

SRCS		:= main.cpp \
			   dataset.cpp

OBJS		:= $(addprefix $(OBJ_DIR)/, $(SRCS:.cpp=.o))
DEPS		:= $(OBJS:.o=.d)

# --------------------------------- Tests ------------------------------------ #

TEST_NAME	:= mlp_tests
TEST_DIR	:= tests/cpp
TEST_OBJ_DIR:= $(OBJ_DIR)/tests

DOCTEST		:= third_party/doctest.h
DOCTEST_URL	:= https://raw.githubusercontent.com/doctest/doctest/v2.4.11/doctest/doctest.h

TEST_SRCS	:= $(wildcard $(TEST_DIR)/*.cpp)
TEST_OBJS	:= $(patsubst $(TEST_DIR)/%.cpp, $(TEST_OBJ_DIR)/%.o, $(TEST_SRCS))
LIB_OBJS	:= $(filter-out $(OBJ_DIR)/main.o, $(OBJS))
DEPS		+= $(TEST_OBJS:.o=.d)

# --------------------------------- Python ----------------------------------- #

VENV		:= .venv
PYTHON		:= $(VENV)/bin/python
PIP			:= $(VENV)/bin/pip
REQS		:= requirements.txt

PLOT		:= scripts/plot.py
METRICS		:= output/metrics.csv

# ------------------------------- Training ----------------------------------- #
# make train                 -> dernier decoupage de preprocess.py, texte + courbes en live
# make train EPOCHS=500      -> 0 = sans limite (fermer la fenetre pour arreter)
# make train DATA=output/datasets/<date>   -> un autre decoupage (ou TRAIN=a.csv VALID=b.csv)
# make train LAYERS="32 16 8" -> une valeur par couche cachee (defaut : 24 24)
# make train SEED=42         -> graine des poids (defaut : aleatoire, affichee pour rejouer le run)
# make train LIVE=0          -> sans fenetre : les epochs dans le terminal, les courbes ensuite avec make plot
# la sortie de make train est aussi gardee dans $(METRICS), que rejouent :
# make plot                  -> image fixe
# make replay                -> animation dans une fenetre
# make replay SAVE=a.mp4     -> animation exportee (.mp4 ou .gif, ~1 min de rendu)
# le modele entraine est enregistre dans output/models/, meme si le run est interrompu :
# make predict               -> recharge le dernier modele et le mesure sur sa validation
# make predict MODEL=output/models/a.txt TEST=b.csv
# chaque run est aussi archive dans output/history/ (un CSV par entrainement) :
# make history               -> tableau de tous les runs (SORT=loss : du meilleur au moins bon)
# make compare               -> courbes des N derniers runs superposees (N=4 par defaut)
# make compare RUNS="output/history/a.csv output/history/b.csv"

# un dossier par decoupage, nomme par sa date (AAAAMMJJ-HHMMSS) : le tri alphabetique donne le plus recent
DATA		?= $(patsubst %/,%,$(dir $(lastword $(sort $(wildcard output/datasets/*/training.csv)))))
TRAIN		?= $(if $(DATA),$(DATA)/training.csv)
VALID		?= $(if $(DATA),$(DATA)/validation.csv)
EPOCHS		?= 100
LAYERS		?=
SEED		?=
LIVE		?= 1
MODEL		?= $(lastword $(sort $(wildcard output/models/*.txt)))
# la validation du decoupage qui a servi a entrainer ce modele, notee dans son fichier
TEST		?= $(if $(MODEL),$(shell sed -n 's/^\# validation : //p' $(MODEL)))
HISTORY		:= scripts/history.py
N			?= 4
RUNS		?= $(shell ls output/history/*.csv 2>/dev/null | tail -n $(N))

# --------------------------------- Display ---------------------------------- #

GREEN		:= \033[0;32m
BLUE		:= \033[0;34m
YELLOW		:= \033[0;33m
RESET		:= \033[0m

# ---------------------------------- Rules ----------------------------------- #

all: $(NAME)

$(NAME): $(OBJS)
	@$(CXX) $(CXXFLAGS) $(OBJS) -o $@
	@printf "$(GREEN)✔ $(NAME) compiled$(RESET)\n"

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp | $(OBJ_DIR)
	@$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(DEPFLAGS) -c $< -o $@
	@printf "$(BLUE)  compiling$(RESET) $<\n"

$(OBJ_DIR):
	@mkdir -p $@

# Test binary: project objects (without main.o) + test objects
$(TEST_NAME): $(LIB_OBJS) $(TEST_OBJS)
	@$(CXX) $(CXXFLAGS) $^ -o $@
	@printf "$(GREEN)✔ $(TEST_NAME) compiled$(RESET)\n"

$(TEST_OBJ_DIR)/%.o: $(TEST_DIR)/%.cpp | $(DOCTEST)
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(DEPFLAGS) -c $< -o $@
	@printf "$(BLUE)  compiling$(RESET) $<\n"

# doctest single header, fetched once
$(DOCTEST):
	@mkdir -p $(dir $@)
	@curl -fsSL $(DOCTEST_URL) -o $@
	@printf "$(GREEN)✔ doctest downloaded$(RESET)\n"

# Python virtual environment, rebuilt only when requirements.txt changes
$(VENV): $(REQS)
	@python3 -m venv $(VENV)
	@$(PIP) install --quiet -r $(REQS)
	@touch $(VENV)
	@printf "$(GREEN)✔ python environment ready$(RESET)\n"

venv: $(VENV)

plot: $(VENV)
	@$(PYTHON) $(PLOT) $(METRICS)

train: $(NAME) $(VENV)
	@test -n "$(TRAIN)" || { printf "no dataset in output/datasets/, run scripts/preprocess.py first\n" >&2; exit 1; }
	@printf "$(BLUE)  training$(RESET) $(TRAIN)\n$(BLUE)  validation$(RESET) $(VALID)\n"
	@./$(NAME) $(TRAIN) --validation $(VALID) --epochs $(EPOCHS) $(if $(strip $(LAYERS)),--layer $(LAYERS)) $(if $(SEED),--seed $(SEED)) --color | tee $(METRICS) $(if $(filter 0,$(LIVE)),,/dev/stderr | $(PYTHON) $(PLOT) - --live)

predict: $(NAME)
	@test -n "$(MODEL)" || { printf "no model in output/models/, run make train first\n" >&2; exit 1; }
	@test -n "$(TEST)" || { printf "no validation file for $(MODEL), use make predict TEST=file.csv\n" >&2; exit 1; }
	@./$(NAME) $(TEST) --predict $(MODEL)

history: $(VENV)
	@$(PYTHON) $(HISTORY) $(if $(SORT),--sort $(SORT))

compare: $(VENV)
	@test -n "$(RUNS)" || { printf "no run in output/history/, run make train first\n" >&2; exit 1; }
	@$(PYTHON) $(PLOT) $(RUNS) $(if $(SAVE),--save $(SAVE))

replay: $(VENV)
	@test -f $(METRICS) || { printf "no $(METRICS) yet, run make train first\n" >&2; exit 1; }
	@$(PYTHON) $(PLOT) $(METRICS) --animate $(if $(SAVE),--save $(SAVE))

test: test_cpp test_py

test_cpp: $(TEST_NAME)
	@./$(TEST_NAME)

test_py: $(VENV)
	@$(PYTHON) -m pytest

clean:
	@rm -rf $(OBJ_DIR)
	@printf "$(YELLOW)✘ objects removed$(RESET)\n"

fclean: clean
	@rm -f $(NAME) $(TEST_NAME)
	@printf "$(YELLOW)✘ $(NAME) removed$(RESET)\n"

vclean:
	@rm -rf $(VENV)
	@printf "$(YELLOW)✘ python environment removed$(RESET)\n"

re: fclean all

-include $(DEPS)

.PHONY: all clean fclean vclean re venv plot train predict replay history compare test test_cpp test_py
