import json
import os

class LiteDB:
    def __init__(self, filename): #This funciton serves as setting a filename for the first time or reading the existing filename
        self.filename = filename # set the filename as the passed in param
        if os.path.exists(self.filename): # if the file already exists
            with open((self.filename), "r") as f: # open the file described as f
                self.data = json.load(f) # set the data as the data of the json file
        else: # if it doesn't exist, we have to set the file as the passed in filename
            self.data = {}
    def get(self, key): # get gets the key from the filename and returns the value of the key
        return self.data.get(key, None)

    def set(self, key, value): # set takes new data the user provides and:
        # sets it into RAM (self.data) and Saves it to disk (_save())
        self.data[key] = value
        self._save() # update data on disk
    def delete(self, key): # delete the key/value here, handle specific case
        try:
            self.data.pop(key)
            self._save() # update data on disk
        except KeyError:
            return None
        



    #private
    def _save(self): # should keep disk in sync with memory after every write
        with open((self.filename), "w") as f: # open the file described as f
            # f.write(data) no need since text, use json
            json.dump(self.data, f)



db = LiteDB("myname.json")
# db.set("name", "Nicks")
# db.set("age", 25)
# db.set("city", "Arcadia")

# print(db.get("name"))
# print(db.get("age"))
# print(db.get("city"))
# print(db.get("job"))  # doesn't exist

# db.delete("city")
# print(db.get("city"))  # should be None now

print(db.get("name"))
print(db.get("age"))