"""Streamlit-to-FastAPI transport; API key is kept server-side."""
import requests

class APIError(RuntimeError):
    pass

class APIClient:
    def __init__(self,url,key=""):
        self.url=url.rstrip("/")
        self.headers={"X-API-Key":key} if key else {}

    def _request(self,method,path,**kwargs):
        try:
            r=requests.request(method,self.url+path,headers=self.headers,
                               timeout=(8,180),**kwargs)
            if not r.ok:
                try:
                    detail=r.json().get("detail", "Request failed.")
                except (ValueError,AttributeError):
                    detail="Request failed."
                if not isinstance(detail,str):
                    detail="Request data rejected."
                raise APIError(f"API {r.status_code}: {detail}")
            payload=r.json()
            if not isinstance(payload,dict):
                raise APIError("API returned an unexpected response.")
            return payload
        except requests.exceptions.RequestException as exc:
            raise APIError("Cannot reach the API. Confirm the backend is running and the URL is correct.") from exc
        except ValueError as exc:
            raise APIError("API returned invalid JSON.") from exc

    def health(self):
        return self._request("GET","/health")

    def ready(self):
        return self._request("GET","/ready")

    def predict(self,data,explain):
        return self._request("POST","/v1/predict",
            files={"file":("xray",data,"application/octet-stream")},data={"explain":str(explain).lower()})

    def batch(self,payloads):
        return self._request("POST","/v1/predict/batch",
            files=[("files",("xray",b,"application/octet-stream")) for b in payloads])

    def model_info(self):
        return self._request("GET","/v1/model")
