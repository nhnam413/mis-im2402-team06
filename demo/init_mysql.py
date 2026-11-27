from src.database_service import setup,import_if_empty
setup()
print('MySQL đã sẵn sàng. Số bản ghi nhập từ JSONL:',import_if_empty())
