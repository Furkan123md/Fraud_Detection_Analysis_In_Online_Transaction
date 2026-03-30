import streamlit as st
print('version', st.__version__)
print('has experimental_rerun', hasattr(st,'experimental_rerun'))
print('has rerun', hasattr(st,'rerun'))
print('has stop', hasattr(st,'stop'))
print('has runtime', hasattr(st,'runtime'))
