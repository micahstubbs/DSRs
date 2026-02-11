use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::HashMap, collections::HashSet, ops::Index};

#[derive(Serialize, Deserialize, Default, Debug, Clone)]
pub struct Example {
    pub data: HashMap<String, Value>,
    pub input_keys: Vec<String>,
    pub output_keys: Vec<String>,
    #[serde(skip)]
    pub node_id: Option<usize>,
}

impl Example {
    pub fn new(
        data: HashMap<String, Value>,
        input_keys: Vec<String>,
        output_keys: Vec<String>,
    ) -> Self {
        let output_keys = if !output_keys.is_empty() {
            output_keys
        } else if !input_keys.is_empty() {
            let input_set: HashSet<&str> = input_keys.iter().map(|s| s.as_str()).collect();
            data.keys()
                .filter(|key| !input_set.contains(key.as_str()))
                .cloned()
                .collect()
        } else {
            vec![]
        };

        Self {
            data,
            input_keys,
            output_keys,
            node_id: None,
        }
    }

    pub fn get(&self, key: &str, default: Option<&str>) -> Value {
        match self.data.get(key) {
            Some(v) => v.clone(),
            None => match default {
                Some(d) => Value::String(d.to_string()),
                None => Value::String(String::new()),
            },
        }
    }

    /// Returns a reference to the value without cloning, if present.
    pub fn get_ref(&self, key: &str) -> Option<&Value> {
        self.data.get(key)
    }

    pub fn keys(&self) -> Vec<String> {
        self.data.keys().cloned().collect()
    }

    pub fn values(&self) -> Vec<Value> {
        self.data.values().cloned().collect()
    }

    pub fn set_input_keys(&mut self, keys: Vec<String>) {
        self.input_keys = keys;
        let input_set: HashSet<&str> = self.input_keys.iter().map(|s| s.as_str()).collect();
        self.output_keys = self
            .data
            .keys()
            .filter(|key| !input_set.contains(key.as_str()))
            .cloned()
            .collect();
    }

    pub fn with_input_keys(&self, keys: Vec<String>) -> Self {
        let key_set: HashSet<&str> = keys.iter().map(|s| s.as_str()).collect();
        let output_keys = self
            .data
            .keys()
            .filter(|key| !key_set.contains(key.as_str()))
            .cloned()
            .collect();

        Self {
            data: self.data.clone(),
            input_keys: keys,
            output_keys,
            node_id: self.node_id,
        }
    }

    pub fn without(&self, keys: Vec<String>) -> Self {
        use std::collections::HashSet;
        let exclude: HashSet<&str> = keys.iter().map(|s| s.as_str()).collect();
        Self {
            data: self
                .data
                .iter()
                .filter(|(key, _)| !exclude.contains(key.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            input_keys: self
                .input_keys
                .iter()
                .filter(|key| !exclude.contains(key.as_str()))
                .cloned()
                .collect(),
            output_keys: self
                .output_keys
                .iter()
                .filter(|key| !exclude.contains(key.as_str()))
                .cloned()
                .collect(),
            node_id: self.node_id,
        }
    }
}

impl IntoIterator for Example {
    type Item = (String, Value);
    type IntoIter = std::collections::hash_map::IntoIter<String, Value>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

impl Index<String> for Example {
    type Output = Value;

    fn index(&self, index: String) -> &Self::Output {
        &self.data[&index]
    }
}

impl Index<&str> for Example {
    type Output = Value;

    fn index(&self, index: &str) -> &Self::Output {
        &self.data[index]
    }
}
