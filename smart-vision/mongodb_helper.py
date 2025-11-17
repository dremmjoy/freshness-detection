from pymongo import MongoClient
import os
class MongoHelper:
    def __init__(self, uri=None, db_name='smartvision'):
        uri = uri or os.getenv('MONGO_URI')
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
    def insert_result(self, collection='results', doc=None):
        if doc: return self.db[collection].insert_one(doc).inserted_id
    def get_recent(self, collection='results', limit=50):
        return list(self.db[collection].find().sort([('_id', -1)]).limit(limit))
