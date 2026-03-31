run:
	python lc_demo.py

clean:
	rm -rf screenshots/*

env:
	sudo apt update
	sudo apt install libxrender1
	sudo apt-get install libgles2-mesa-dev
	pip install -q -U google-genai
	pip install pyvista shortuuid
	pip install langchain_google_genai
	pip install langchain_openai
	pip install langgraph
	pip install oss2 jinja2

.SILENT: run clean

.PHONY: run clean env