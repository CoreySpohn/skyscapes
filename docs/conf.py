"""Sphinx configuration file."""

import skyscapes

project = "skyscapes"
copyright = "2026, Corey Spohn"
author = "Corey Spohn"
version = skyscapes.__version__
release = skyscapes.__version__

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",
    "autoapi.extension",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinxcontrib.mermaid",
    "IPython.sphinxext.ipython_console_highlighting",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "optixstuff": ("https://optixstuff.readthedocs.io/en/latest/", None),
    "coronagraphoto": ("https://coronagraphoto.readthedocs.io/en/latest/", None),
    "yippy": ("https://yippy.readthedocs.io/en/latest/", None),
}

templates_path = []
exclude_patterns = ["_build", ".build", "Thumbs.db", ".DS_Store"]

language = "en"

autoapi_dirs = ["../src"]
autoapi_ignore = ["**/*version.py"]
autodoc_typehints = "description"
# AutoAPI lists each re-exported class under the package and its defining module, so a
# bare annotation such as SpectralRead resolves to two targets on the top-level page.
# The duplicate is an artifact of the re-export.
suppress_warnings = ["ref.python"]
# AutoAPI already indexes fields; Napoleon should render their descriptions only.
napoleon_use_ivar = True

myst_enable_extensions = ["amsmath", "dollarmath"]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"
html_static_path = []
master_doc = "index"
# html_logo = "_static/logo.png"
# html_favicon = "_static/favicon.ico"
html_title = "skyscapes"
html_sidebars = {"posts/*": ["sbt-sidebar-nav.html"]}

html_theme_options = {
    "repository_url": "https://www.github.com/CoreySpohn/skyscapes",
    "repository_branch": "main",
    "use_repository_button": True,
    "show_toc_level": 2,
}
html_context = {
    "default_mode": "dark",
}
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
}
nb_execution_mode = "off"
nb_execution_timeout = 300
