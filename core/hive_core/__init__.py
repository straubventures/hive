"""Shared, audited code used by both the Hive server and the Hive worker.

Nothing in here executes code received from the network. Recipes are plain
JSON validated against a fixed schema; models are built only from the classes
defined in models.py.
"""
__version__ = "0.1.0"
