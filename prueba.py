# src/data/fetcher.py
"""
Sistema de obtención de datos mejorado para Proyecto Quimera
Soporta múltiples fuentes de datos con fallback automático
Utiliza todos los núcleos de CPU para descargas paralelas
"""

import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps
import json
from abc import ABC, abstractmethod
import multiprocessing as mp
from queue import Queue
import threading
from collections import deque


# Importar configuración y caché desde core
from src.core.config_manager import config_manager, data_cache, TradingConfig

# Configuración de logging
logger = logging.getLogger(__name__)

# Número de workers para descargas paralelas
NUM_CORES = mp.cpu_count()
MAX_DOWNLOAD_WORKERS = min(NUM_CORES * 2, 20)  # Más workers para I/O bound tasks

def retry_with_backoff(max_retries: int = 3, initial_delay: float = 1.0, backoff_factor: float = 2.0):
    """Decorador para reintentar funciones con backoff exponencial"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.warning(f"Intento {attempt + 1} falló para {func.__name__}: {e}. Reintentando en {delay}s...")
                        time.sleep(delay)
                        delay *= backoff_factor
                    else:
                        logger.error(f"Todos los intentos fallaron para {func.__name__}: {e}")
            
            raise last_exception
        return wrapper
    return decorator

class DataSource(ABC):
    """Clase base abstracta para fuentes de datos"""
    
    @abstractmethod
    def get_daily_prices(self, symbol: str, start_date: str = None, end_date: str = None) -> Optional[pd.DataFrame]:
        pass
    
    @abstractmethod
    def get_intraday_prices(self, symbol: str, interval: str = '5min') -> Optional[pd.DataFrame]:
        pass
    
    @abstractmethod
    def get_fundamental_data(self, symbol: str) -> Optional[Dict]:
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        pass

class RateLimiter:
    def __init__(self, calls_per_minute=75):
        self.calls_per_minute = calls_per_minute
        self.calls = deque()
        self._lock = threading.Lock()
        
    def wait_if_needed(self):
        with self._lock:
            now = time.time()
            # Limpiar llamadas antiguas
            while self.calls and self.calls[0] < now - 60:
                self.calls.popleft()
            
            if len(self.calls) >= self.calls_per_minute:
                sleep_time = 60 - (now - self.calls[0]) + 0.1
                time.sleep(sleep_time)
            
            self.calls.append(now)


class AlphaVantageSource(DataSource):
    """
    Fuente de datos de Alpha Vantage con gestión de rate limiting y entitlement para premium.
    """
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://www.alphavantage.co/query"
        self.rate_limiter = RateLimiter(calls_per_minute=75)

    def _rate_limit(self):
        self.rate_limiter.wait_if_needed()        

    @retry_with_backoff(max_retries=3)
    def get_daily_prices(self, symbol: str, start_date: str = None, end_date: str = None) -> Optional[pd.DataFrame]:
        self._rate_limit()
        params = {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": symbol, 
            "apikey": self.api_key, 
            "outputsize": "full",
            "datatype": "json"
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # AÑADIR ESTE DEBUGGING:
            logger.debug(f"Respuesta de API para {symbol}: {list(data.keys())}")
            
            # AÑADIR VERIFICACIÓN MEJORADA:
            if "Error Message" in data:
                logger.error(f"Error de API para {symbol}: {data['Error Message']}")
                return None
            
            if "Note" in data:  # Límite de API alcanzado
                logger.warning(f"Límite de API alcanzado: {data['Note']}")
                time.sleep(60)  # Esperar 1 minuto
                return None
                
            if "Information" in data:  # Mensaje informativo
                logger.warning(f"Información de API: {data['Information']}")
                return None
            
            if "Time Series (Daily)" not in data:
                logger.error(f"Estructura inesperada para {symbol}. Keys: {list(data.keys())}")
                # INTENTAR CON TIME SERIES SIN ADJUSTED:
                if "Time Series (Daily)" in data:
                    df = pd.DataFrame.from_dict(data["Time Series (Daily)"], orient='index')
                else:
                    return None
            else:
                df = pd.DataFrame.from_dict(data["Time Series (Daily)"], orient='index')
                #Continuacion de metodo
                df.index = pd.to_datetime(df.index)
                df = df.astype(float).sort_index()
                df.rename(columns={
                    '1. open': 'open', '2. high': 'high', '3. low': 'low', '4. close': 'close',
                    '5. adjusted close': 'adjusted_close', '6. volume': 'volume',
                    '7. dividend amount': 'dividend', '8. split coefficient': 'split_coefficient'
                }, inplace=True)
                if start_date: df = df[df.index >= pd.to_datetime(start_date)]
                if end_date: df = df[df.index <= pd.to_datetime(end_date)]
                logger.info(f"Historial completo obtenido para {symbol}: {len(df)} registros")
                return df

        except Exception as e:
            logger.error(f"Error crítico obteniendo datos de Alpha Vantage para {symbol}: {e}")
            raise

    # MÉTODO RESTAURADO
    @retry_with_backoff(max_retries=3)
    def get_intraday_prices(self, symbol: str, interval: str = '5min') -> Optional[pd.DataFrame]:
        self._rate_limit()
        params = {
            "function": "TIME_SERIES_INTRADAY", "symbol": symbol, "interval": interval,
            "apikey": self.api_key, "outputsize": "compact", "datatype": "json"
        }
        try:
            response = requests.get(self.base_url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            time_series_key = f"Time Series ({interval})"
            if time_series_key not in data:
                logger.warning(f"Datos intradía no encontrados para {symbol} con intervalo {interval}.")
                return None
            df = pd.DataFrame.from_dict(data[time_series_key], orient='index')
            df.index = pd.to_datetime(df.index)
            df = df.astype(float).sort_index()
            df.rename(columns={
                '1. open': 'open', '2. high': 'high',
                '3. low': 'low', '4. close': 'close', '5. volume': 'volume'
            }, inplace=True)
            return df
        except Exception as e:
            logger.error(f"Error obteniendo datos intradía para {symbol}: {e}")
            return None

    # MÉTODO RESTAURADO
    @retry_with_backoff(max_retries=3)
    def get_fundamental_data(self, symbol: str) -> Optional[Dict]:
        results = {}
        base_params = {"symbol": symbol, "apikey": self.api_key}
        try:
            for func_name in ["INCOME_STATEMENT", "BALANCE_SHEET", "OVERVIEW"]:
                self._rate_limit()
                params = {"function": func_name, **base_params}
                response = requests.get(self.base_url, params=params, timeout=15)
                response.raise_for_status()
                data = response.json()
                if "Symbol" in data: # Una clave común en respuestas válidas
                    results[func_name.lower()] = data
            return results if results else None
        except Exception as e:
            logger.error(f"Error obteniendo datos fundamentales para {symbol}: {e}")
            return None

    def is_available(self) -> bool:
        """
        Verifica si la fuente está disponible y proporciona logs detallados en caso de error.
        """
        try:
            params = {
                "function": "GLOBAL_QUOTE",
                "symbol": "MSFT",
                "apikey": self.api_key
            }
            # Un timeout más largo para descartar problemas de red lenta
            response = requests.get(self.base_url, params=params, timeout=20)
            
            # Loguear el código de estado para más información
            logger.info(f"Health Check: Recibido código de estado HTTP {response.status_code} de Alpha Vantage.")
            
            # Si el código no es 200, la petición falló a nivel de servidor
            response.raise_for_status()
            
            # Verificar si la respuesta JSON es válida y contiene datos
            data = response.json()
            if "Global Quote" in data and data["Global Quote"]:
                return True
            else:
                logger.warning(f"Health Check fallido: La respuesta de la API no contiene datos válidos. Respuesta: {data}")
                return False
        
        except requests.exceptions.Timeout:
            logger.error("Health Check fallido: La petición a la API ha expirado (Timeout). Posible problema de red o firewall.")
            return False
        except requests.exceptions.SSLError as e:
            logger.error(f"Health Check fallido: Error de SSL. Revisa los certificados de tu entorno Python/Conda. Error: {e}")
            return False
        except requests.exceptions.RequestException as e:
            logger.error(f"Health Check fallido: Error general de red al intentar conectar con la API. Error: {e}")
            return False
        except Exception as e:
            logger.error(f"Health Check fallido: Ocurrió un error inesperado. Error: {e}")
            return False

class DataFetcher:
    """Orquestador principal de obtención de datos con fallback automático y paralelización"""
    
    def __init__(self):
        self.config = config_manager.config
        self.cache = data_cache
        
        # Inicializar fuentes de datos
        self.alpha_vantage = AlphaVantageSource(config_manager.api_key)
               
        # Orden de prioridad de fuentes
        self.sources_priority = [self.alpha_vantage]
        
        # Pool de threads para descargas paralelas
        self.executor = ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS)
        
        logger.info(f"DataFetcher inicializado con {MAX_DOWNLOAD_WORKERS} workers y {len(self.sources_priority)} fuentes de datos")

    def diagnose_ticker(self, symbol: str):
        """Diagnostica problemas con un ticker específico."""
        logger.info(f"=== DIAGNÓSTICO PARA {symbol} ===")
        
        # Test 1: Conexión básica
        params = {
            "function": "GLOBAL_QUOTE",
            "symbol": symbol,
            "apikey": self.alpha_vantage.api_key
        }
        
        try:
            response = requests.get(self.alpha_vantage.base_url, params=params, timeout=10)
            logger.info(f"HTTP Status: {response.status_code}")
            data = response.json()
            logger.info(f"Response keys: {list(data.keys())}")
            
            if "Global Quote" in data and data["Global Quote"]:
                logger.info(f"✅ Ticker {symbol} existe y tiene datos")
                logger.info(f"Precio actual: {data['Global Quote'].get('05. price', 'N/A')}")
            else:
                logger.error(f"❌ No se encontraron datos para {symbol}")
                logger.info(f"Respuesta completa: {json.dumps(data, indent=2)}")
                
        except Exception as e:
            logger.error(f"Error en diagnóstico: {e}")
        
        logger.info("=== FIN DIAGNÓSTICO ===")

    
    def get_daily_prices(self, symbol: str, use_cache: bool = True, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """
        Obtiene precios diarios con fallback automático entre fuentes
        
        Args:
            symbol: Símbolo del activo
            use_cache: Si usar caché local
            force_refresh: Forzar actualización desde API
        """
        # Intentar obtener del caché primero
        if use_cache and not force_refresh:
            cached_data = self.cache.get_price_data(symbol)
            if cached_data is not None:
                last_date = cached_data.index[-1] if not cached_data.empty else None
                if last_date and (datetime.now() - last_date).days <= 1:
                    logger.info(f"Usando datos en caché para {symbol}")
                    return cached_data
        
        # Intentar obtener de las fuentes en orden de prioridad
        for source in self.sources_priority:
            try:
                logger.info(f"Intentando obtener {symbol} de {source.__class__.__name__}")
                df = source.get_daily_prices(symbol)
                
                if df is not None and not df.empty:
                    # Guardar en caché
                    if use_cache:
                        self.cache.save_price_data(symbol, df)
                    return df
                    
            except Exception as e:
                logger.warning(f"Fallo al obtener {symbol} de {source.__class__.__name__}: {e}")
                continue
        
        logger.error(f"No se pudieron obtener datos para {symbol} de ninguna fuente")
        return None
    
    def get_batch_prices(self, symbols: List[str], use_cache: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Obtiene precios para múltiples símbolos en paralelo usando todos los núcleos de CPU
        
        Args:
            symbols: Lista de símbolos
            use_cache: Si usar caché local
        
        Returns:
            Diccionario con DataFrames de precios por símbolo
        """
        logger.info(f"Obteniendo datos para {len(symbols)} símbolos en paralelo...")
        
        results = {}
        futures = {}
        
        # Lanzar tareas paralelas
        for symbol in symbols:
            future = self.executor.submit(self.get_daily_prices, symbol, use_cache)
            futures[future] = symbol
        
        # Recolectar resultados a medida que se completan
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                df = future.result(timeout=30)
                if df is not None:
                    results[symbol] = df
                    logger.info(f"✓ Datos obtenidos para {symbol}")
                else:
                    logger.warning(f"✗ Sin datos para {symbol}")
            except Exception as e:
                logger.error(f"✗ Error obteniendo {symbol}: {e}")
        
        logger.info(f"Batch completado: {len(results)}/{len(symbols)} símbolos obtenidos")
        return results
    
    def get_intraday_prices(self, symbol: str, interval: str = '5min') -> Optional[pd.DataFrame]:
        """Obtiene precios intradía con fallback"""
        for source in self.sources_priority:
            try:
                df = source.get_intraday_prices(symbol, interval)
                if df is not None:
                    return df
            except Exception as e:
                logger.warning(f"Fallo intradía {symbol} de {source.__class__.__name__}: {e}")
                continue
        return None
    
    def get_fundamental_data(self, symbol: str, use_cache: bool = True) -> Optional[Dict]:
        """Obtiene datos fundamentales con caché"""
        cache_key = f"fundamental_{symbol}"
        
        if use_cache:
            cached = self.cache.get_cached_analysis(cache_key)
            if cached:
                logger.info(f"Usando fundamentales en caché para {symbol}")
                return cached
        
        for source in self.sources_priority:
            try:
                data = source.get_fundamental_data(symbol)
                if data:
                    # Cachear por 24 horas
                    if use_cache:
                        self.cache.cache_analysis(cache_key, data, expiry_hours=24)
                    return data
            except Exception as e:
                logger.warning(f"Fallo fundamentales {symbol} de {source.__class__.__name__}: {e}")
                continue
        
        return None
    
    def get_market_snapshot(self, indices: List[str] = None) -> Dict[str, Any]:
        """
        Obtiene snapshot del mercado en paralelo
        
        Args:
            indices: Lista de índices a monitorear (default: principales índices)
        """
        if indices is None:
            indices = ['SPY', 'QQQ', 'DIA', 'IWM']
        
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'indices': {},
            'status': 'OPEN' if self._is_market_open() else 'CLOSED'
        }
        
        # Obtener datos de índices en paralelo
        index_data = self.get_batch_prices(indices, use_cache=True)
        
        for symbol, df in index_data.items():
            if df is not None and not df.empty:
                latest = df.iloc[-1]
                prev_close = df.iloc[-2]['close'] if len(df) > 1 else latest['close']
                
                snapshot['indices'][symbol] = {
                    'price': latest['close'],
                    'change': latest['close'] - prev_close,
                    'change_pct': ((latest['close'] - prev_close) / prev_close * 100) if prev_close != 0 else 0,
                    'volume': latest['volume'],
                    'date': df.index[-1].strftime('%Y-%m-%d')
                }
        
        return snapshot
    
    def _is_market_open(self) -> bool:
        """Verifica si el mercado está abierto"""
        now = datetime.now()
        # Mercado NYSE: 9:30 AM - 4:00 PM ET, Lunes a Viernes
        if now.weekday() >= 5:  # Sábado o Domingo
            return False
        
        # Convertir a hora del Este (simplificado, no considera DST)
        market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
        
        return market_open <= now <= market_close
    
    def update_portfolio_data(self, symbols: List[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Actualiza datos de todo el portfolio en paralelo
        
        Args:
            symbols: Lista de símbolos (usa config si no se especifica)
        """
        if symbols is None:
            symbols = self.config.portfolio_tickers
        
         # <-- FIX: Asegurarse de que el proxy de mercado siempre se incluya en la descarga
        all_symbols_to_fetch = set(symbols)
        if self.config.market_proxy:
            all_symbols_to_fetch.add(self.config.market_proxy)
        
        symbols_to_fetch = list(all_symbols_to_fetch)
        # --- Fin del FIX ---

        logger.info(f"Actualizando datos del portfolio: {symbols_to_fetch}")
        
        # Obtener datos en paralelo
        portfolio_data = self.get_batch_prices(symbols_to_fetch, use_cache=True)
        
        # Actualizar caché con timestamp
        for symbol, df in portfolio_data.items():
            if df is not None:
                self.cache.save_price_data(symbol, df)
        
        # Limpiar datos antiguos del caché
        self.cache.cleanup_old_data(days_to_keep=30)
        
        return portfolio_data
    
    def get_correlation_matrix(self, symbols: List[str], period_days: int = 252) -> Optional[pd.DataFrame]:
        """
        Calcula matriz de correlación para múltiples activos
        Usa procesamiento paralelo para cálculos intensivos
        """
        # Obtener datos en paralelo
        price_data = self.get_batch_prices(symbols)
        
        if len(price_data) < 2:
            logger.warning("Se necesitan al menos 2 símbolos para calcular correlaciones")
            return None
        
        # Combinar en DataFrame único
        closes = pd.DataFrame()
        for symbol, df in price_data.items():
            if df is not None and 'adjusted_close' in df.columns:
                closes[symbol] = df['adjusted_close']
        
        # Filtrar por período
        if period_days:
            start_date = datetime.now() - timedelta(days=period_days)
            closes = closes[closes.index >= start_date]
        
        # Calcular retornos logarítmicos
        returns = np.log(closes / closes.shift(1))
        
        # Calcular matriz de correlación
        correlation_matrix = returns.corr()
        
        return correlation_matrix
    
    def health_check(self) -> Dict[str, bool]:
        """Verifica el estado de todas las fuentes de datos"""
        status = {}
        
        for source in self.sources_priority:
            source_name = source.__class__.__name__
            status[source_name] = source.is_available()
            logger.info(f"{source_name}: {'✓ Disponible' if status[source_name] else '✗ No disponible'}")
        
        status['cache'] = self.cache is not None
        status['total_workers'] = MAX_DOWNLOAD_WORKERS
        
        return status
    
    def __del__(self):
        """Limpia el pool de threads al destruir el objeto"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)

# Instancia singleton global
data_fetcher = DataFetcher()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE OBTENCIÓN DE DATOS ===")
    
    # Health check
    status = data_fetcher.health_check()
    print("\n📊 Estado del Sistema:")
    for source, available in status.items():
        print(f"  {source}: {'✓' if available else '✗'}")
    
    # Test de obtención individual
    print("\n📈 Test de obtención individual (AAPL):")
    df = data_fetcher.get_daily_prices('AAPL')
    if df is not None:
        print(f"  Registros obtenidos: {len(df)}")
        print(f"  Último precio: ${df['adjusted_close'].iloc[-1]:.2f}")
        print(f"  Fecha: {df.index[-1]:%Y-%m-%d}")
    
    # Test de obtención en batch
    print("\n📊 Test de obtención en batch:")
    portfolio = ['MSFT', 'GOOGL', 'NVDA']
    batch_data = data_fetcher.get_batch_prices(portfolio)
    for symbol, df in batch_data.items():
        if df is not None:
            print(f"  {symbol}: {len(df)} registros, último precio: ${df['adjusted_close'].iloc[-1]:.2f}")
    
    # Test de snapshot del mercado
    print("\n🌍 Snapshot del mercado:")
    snapshot = data_fetcher.get_market_snapshot()
    print(f"  Estado: {snapshot['status']}")
    for idx, data in snapshot['indices'].items():
        print(f"  {idx}: ${data['price']:.2f} ({data['change_pct']:+.2f}%)")
# src/data/processor.py
"""
Sistema de procesamiento de datos con paralelización intensiva
Utiliza todos los núcleos de CPU para cálculos de indicadores técnicos
"""

import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from functools import partial, lru_cache
import warnings
from scipy import stats, signal
from sklearn.preprocessing import StandardScaler, RobustScaler
import talib
import numba
from numba import jit, prange

# Importar configuración
from src.core.config_manager import config_manager, data_cache

# Configuración de logging
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# Número de núcleos para procesamiento paralelo
NUM_CORES = mp.cpu_count()
CHUNK_SIZE = 1000  # Tamaño de chunk para procesamiento por lotes

# Funciones optimizadas con Numba para cálculos intensivos
@jit(nopython=True, parallel=True, cache=True)
def calculate_returns_parallel(prices: np.ndarray) -> np.ndarray:
    """Calcula retornos logarítmicos usando paralelización de Numba"""
    n = len(prices)
    returns = np.zeros(n)
    returns[0] = 0.0
    
    for i in prange(1, n):
        if prices[i-1] != 0:
            returns[i] = np.log(prices[i] / prices[i-1])
        else:
            returns[i] = 0.0
    
    return returns

@jit(nopython=True, parallel=True, cache=True)
def calculate_rolling_stats_parallel(data: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula media y desviación móvil en paralelo"""
    n = len(data)
    means = np.zeros(n)
    stds = np.zeros(n)
    
    for i in prange(window-1, n):
        window_data = data[i-window+1:i+1]
        means[i] = np.mean(window_data)
        stds[i] = np.std(window_data)
    
    # Rellenar valores iniciales con NaN
    for i in range(window-1):
        means[i] = np.nan
        stds[i] = np.nan
    
    return means, stds

@jit(nopython=True, cache=True)
def calculate_zscore(data: np.ndarray, window: int) -> np.ndarray:
    """Calcula Z-score de forma eficiente"""
    means, stds = calculate_rolling_stats_parallel(data, window)
    zscore = np.zeros(len(data))
    
    for i in range(len(data)):
        if not np.isnan(stds[i]) and stds[i] != 0:
            zscore[i] = (data[i] - means[i]) / stds[i]
        else:
            zscore[i] = 0.0
    
    return zscore

class TechnicalIndicators:
    """Calculador de indicadores técnicos con paralelización"""
    
    @staticmethod
    def calculate_all_indicators(df: pd.DataFrame, parallel: bool = True) -> pd.DataFrame:
        """
        Calcula todos los indicadores técnicos en paralelo
        
        Args:
            df: DataFrame con columnas OHLCV
            parallel: Si usar procesamiento paralelo
        """
        if parallel and len(df) > CHUNK_SIZE:
            return TechnicalIndicators._calculate_parallel(df)
        else:
            return TechnicalIndicators._calculate_sequential(df)
    
    @staticmethod
    def _calculate_sequential(df: pd.DataFrame) -> pd.DataFrame:
        """Calcula indicadores de forma secuencial"""
        result = df.copy()
        
        # Indicadores de tendencia
        result['SMA_20'] = ta.sma(result['close'], length=20)
        result['SMA_50'] = ta.sma(result['close'], length=50)
        result['SMA_200'] = ta.sma(result['close'], length=200)
        result['EMA_12'] = ta.ema(result['close'], length=12)
        result['EMA_26'] = ta.ema(result['close'], length=26)
        
        # MACD
        macd = ta.macd(result['close'])
        if macd is not None:
            result = pd.concat([result, macd], axis=1)
        
        # Bollinger Bands
        bbands = ta.bbands(result['close'], length=20, std=2)
        if bbands is not None:
            result = pd.concat([result, bbands], axis=1)
        
        # RSI
        result['RSI_14'] = ta.rsi(result['close'], length=14)
        
        # Stochastic
        stoch = ta.stoch(result['high'], result['low'], result['close'])
        if stoch is not None:
            result = pd.concat([result, stoch], axis=1)
        
        # ATR (Average True Range)
        result['ATR_14'] = ta.atr(result['high'], result['low'], result['close'], length=14)
        
        # Volume indicators
        result['OBV'] = ta.obv(result['close'], result['volume'])
        result['VWAP'] = ta.vwap(result['high'], result['low'], result['close'], result['volume'])
        
        # Momentum
        result['MOM_10'] = ta.mom(result['close'], length=10)
        result['ROC_10'] = ta.roc(result['close'], length=10)
        
        return result
    
    @staticmethod
    def _calculate_parallel(df: pd.DataFrame) -> pd.DataFrame:
        """Calcula indicadores usando múltiples threads (no procesos)"""
        logger.info(f"Calculando indicadores en paralelo con {NUM_CORES} núcleos")
        
        # CAMBIO: Usar ThreadPoolExecutor en lugar de ProcessPoolExecutor
        from concurrent.futures import ThreadPoolExecutor
        
        indicator_groups = [
            ('trend', ['SMA_20', 'SMA_50', 'SMA_200', 'EMA_12', 'EMA_26']),
            ('momentum', ['RSI_14', 'MOM_10', 'ROC_10']),
            ('volatility', ['ATR_14', 'BBL_20_2.0', 'BBM_20_2.0', 'BBU_20_2.0']),
            ('volume', ['OBV', 'VWAP']),
            ('oscillators', ['STOCHk_14_3_3', 'STOCHd_14_3_3'])
        ]
        
        with ThreadPoolExecutor(max_workers=min(NUM_CORES, len(indicator_groups))) as executor:
            futures = {}
            for group_name, indicators in indicator_groups:
                future = executor.submit(
                    TechnicalIndicators._calculate_indicator_group,
                    df, group_name
                )
                futures[future] = group_name
            
            result = df.copy()
            for future in as_completed(futures):
                group_name = futures[future]
                try:
                    group_df = future.result()
                    new_cols = [col for col in group_df.columns if col not in result.columns]
                    result = pd.concat([result, group_df[new_cols]], axis=1)
                except Exception as e:
                    logger.error(f"Error calculando grupo {group_name}: {e}")
        
        return result
    
    @staticmethod
    def _calculate_indicator_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
        """Calcula un grupo específico de indicadores"""
        result = pd.DataFrame(index=df.index)
        
        if group == 'trend':
            result['SMA_20'] = df['close'].rolling(window=20).mean()
            result['SMA_50'] = df['close'].rolling(window=50).mean()
            result['SMA_200'] = df['close'].rolling(window=200).mean()
            result['EMA_12'] = df['close'].ewm(span=12).mean()
            result['EMA_26'] = df['close'].ewm(span=26).mean()
            
        elif group == 'momentum':
            result['RSI_14'] = ta.rsi(df['close'], length=14)
            result['MOM_10'] = df['close'].diff(10)
            result['ROC_10'] = (df['close'] / df['close'].shift(10) - 1) * 100
            
        elif group == 'volatility':
            result['ATR_14'] = ta.atr(df['high'], df['low'], df['close'], length=14)
            bb = ta.bbands(df['close'], length=20, std=2)
            if bb is not None:
                result = pd.concat([result, bb], axis=1)
                
        elif group == 'volume':
            result['OBV'] = ta.obv(df['close'], df['volume'])
            result['VWAP'] = ta.vwap(df['high'], df['low'], df['close'], df['volume'])
            
        elif group == 'oscillators':
            stoch = ta.stoch(df['high'], df['low'], df['close'])
            if stoch is not None:
                result = pd.concat([result, stoch], axis=1)
        
        return result

class DataProcessor:
    """Procesador principal de datos con capacidades avanzadas"""
    # Variable de clase para singleton de pools
    _thread_pool = None
    
    def __init__(self):
        self.config = config_manager.config
        self.cache = data_cache
        self.scaler = RobustScaler()
        
        # CAMBIO: NO inicializar los pools aquí
        self.process_pool = None
        self.thread_pool = None
        
        logger.info(f"DataProcessor inicializado con {NUM_CORES} núcleos para cálculos intensivos")
    
    def _get_thread_pool(self):
        """Lazy initialization del thread pool"""
        if self.thread_pool is None:
            self.thread_pool = ThreadPoolExecutor(max_workers=NUM_CORES * 2)
        return self.thread_pool
    
    def process_price_data(self, df: pd.DataFrame, 
                          calculate_indicators: bool = True,
                          calculate_features: bool = True) -> pd.DataFrame:
        """
        Procesa datos de precios con todas las transformaciones
        
        Args:
            df: DataFrame con datos OHLCV
            calculate_indicators: Si calcular indicadores técnicos
            calculate_features: Si calcular features adicionales
        """
        if df is None or df.empty:
            logger.warning("DataFrame vacío recibido")
            return None
        
        result = df.copy()
        
        # 1. Limpieza de datos
        result = self._clean_data(result)
        
        # 2. Calcular retornos usando Numba paralelo
        if 'adjusted_close' in result.columns:
            prices = result['adjusted_close'].values
        else:
            prices = result['close'].values
        
        result['log_returns'] = calculate_returns_parallel(prices)
        result['simple_returns'] = result['close'].pct_change()
        
        # 3. Calcular indicadores técnicos en paralelo
        if calculate_indicators:
            result = TechnicalIndicators.calculate_all_indicators(result, parallel=True)
        
        # 4. Calcular features estadísticos
        if calculate_features:
            result = self._calculate_statistical_features(result)
        
        # 5. Calcular señales de trading
        result = self._calculate_trading_signals(result)
        
        # 6. Limpiar NaN resultantes
        result = result.fillna(method='ffill').fillna(0)
        
        logger.info(f"Procesamiento completado: {len(result)} filas, {len(result.columns)} columnas")
        return result
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Limpia y valida datos"""
        # Eliminar duplicados
        df = df[~df.index.duplicated(keep='first')]
        
        # Ordenar por fecha
        df = df.sort_index()
        
        # Rellenar valores faltantes
        df = df.fillna(method='ffill')
        
        # Detectar y manejar outliers
        for col in ['open', 'high', 'low', 'close']:
            if col in df.columns:
                df[col] = self._handle_outliers(df[col])
        
        return df
    
    def _handle_outliers(self, series: pd.Series, n_std: float = 5) -> pd.Series:
        """Maneja outliers usando z-score"""
        # Obtener solo valores no-NaN
        non_nan_values = series.dropna()
        
        if len(non_nan_values) == 0:
            return series
        
        # Calcular z-scores solo para valores válidos
        z_scores = np.abs(stats.zscore(non_nan_values))
        
        # Crear máscara de outliers
        outlier_mask = z_scores > n_std
        
        # Aplicar la limpieza
        clean_series = series.copy()
        
        # Marcar outliers como NaN usando los índices originales
        outlier_indices = non_nan_values[outlier_mask].index
        clean_series.loc[outlier_indices] = np.nan
        
        # Interpolar valores faltantes
        clean_series = clean_series.interpolate(method='linear', limit_direction='both')
        
        return clean_series
    
    def _calculate_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcula features estadísticos avanzados"""
        result = df.copy()
        
        # Volatilidad realizada (múltiples ventanas)
        for window in [5, 10, 20, 60]:
            result[f'realized_vol_{window}'] = (
                result['log_returns'].rolling(window).std() * np.sqrt(252)
            )
        
        # Skewness y Kurtosis
        result['skew_20'] = result['log_returns'].rolling(20).skew()
        result['kurt_20'] = result['log_returns'].rolling(20).kurt()
        
        # Z-Score usando Numba
        result['zscore_20'] = calculate_zscore(result['close'].values, 20)
        
        # Hurst Exponent (memoria de largo plazo)
        result['hurst_100'] = result['close'].rolling(100).apply(
            self._calculate_hurst_exponent, raw=True
        )
        
        # Correlación con volumen
        result['price_volume_corr'] = (
            result['close'].rolling(20).corr(result['volume']).fillna(0)
        )
        
        # Rango percentil
        result['percentile_rank_50'] = (
            result['close'].rolling(50).rank(pct=True)
        )
        
        return result
    
    @staticmethod
    def _calculate_hurst_exponent(series: np.ndarray) -> float:
        """Calcula el exponente de Hurst para una serie"""
        if len(series) < 20:
            return np.nan
        
        try:
            # Rango reescalado
            lags = range(2, min(20, len(series)//2))
            tau = [np.std(np.subtract(series[lag:], series[:-lag])) for lag in lags]
            
            # Ajuste lineal en escala log-log
            poly = np.polyfit(np.log(lags), np.log(tau), 1)
            return poly[0] * 2.0
        except:
            return np.nan
    
    def _calculate_trading_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Genera señales de trading basadas en indicadores"""
        result = df.copy()
        
        # Señal de cruce de medias móviles
        if 'SMA_20' in result.columns and 'SMA_50' in result.columns:
            result['ma_cross_signal'] = np.where(
                result['SMA_20'] > result['SMA_50'], 1, -1
            )
        
        # Señal RSI
        if 'RSI_14' in result.columns:
            result['rsi_signal'] = np.where(
                result['RSI_14'] < 30, 1,  # Sobreventa
                np.where(result['RSI_14'] > 70, -1, 0)  # Sobrecompra
            )
        
        # Señal Bollinger Bands
        if 'BBL_20_2.0' in result.columns and 'BBU_20_2.0' in result.columns:
            result['bb_signal'] = np.where(
                result['close'] < result['BBL_20_2.0'], 1,
                np.where(result['close'] > result['BBU_20_2.0'], -1, 0)
            )
        
        # Señal compuesta (votación)
        signal_cols = [col for col in result.columns if col.endswith('_signal')]
        if signal_cols:
            result['composite_signal'] = result[signal_cols].mean(axis=1)
            result['trade_signal'] = np.where(
                result['composite_signal'] > 0.5, 1,
                np.where(result['composite_signal'] < -0.5, -1, 0)
            )
        
        return result
    
    def process_portfolio_batch(self, data_dict: Dict[str, pd.DataFrame],
                              parallel: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Procesa múltiples activos en paralelo usando threads
        """
        logger.info(f"Procesando {len(data_dict)} activos {'en paralelo' if parallel else 'secuencialmente'}")
        
        if not parallel or len(data_dict) == 1:
            # Procesamiento secuencial
            results = {}
            for symbol, df in data_dict.items():
                try:
                    results[symbol] = self.process_price_data(df)
                    logger.info(f"✓ Procesado: {symbol}")
                except Exception as e:
                    logger.error(f"✗ Error procesando {symbol}: {e}")
                    results[symbol] = None
        else:
            # CAMBIO: Usar ThreadPoolExecutor
            from concurrent.futures import ThreadPoolExecutor
            results = {}
            
            with ThreadPoolExecutor(max_workers=min(len(data_dict), NUM_CORES)) as executor:
                futures = {
                    executor.submit(self.process_price_data, df): symbol
                    for symbol, df in data_dict.items()
                }
                
                for future in as_completed(futures):
                    symbol = futures[future]
                    try:
                        results[symbol] = future.result(timeout=30)
                        logger.info(f"✓ Procesado: {symbol}")
                    except Exception as e:
                        logger.error(f"✗ Error procesando {symbol}: {e}")
                        results[symbol] = None
        
        import gc
        gc.collect()
        return results
        
    def calculate_portfolio_metrics(self, processed_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Calcula métricas a nivel de portfolio
        
        Args:
            processed_data: Diccionario con datos procesados por símbolo
        """
        # Extraer retornos
        returns_dict = {}
        for symbol, df in processed_data.items():
            if df is not None and 'log_returns' in df.columns:
                returns_dict[symbol] = df['log_returns']
        
        if not returns_dict:
            return pd.DataFrame()
        
        # Combinar en DataFrame
        returns_df = pd.DataFrame(returns_dict)
        
        # Calcular métricas de portfolio
        metrics = pd.DataFrame(index=returns_df.index)
        
        # Portfolio equalizado
        metrics['portfolio_return'] = returns_df.mean(axis=1)
        metrics['portfolio_volatility'] = returns_df.std(axis=1)
        
        # Sharpe Ratio móvil
        metrics['rolling_sharpe'] = (
            metrics['portfolio_return'].rolling(252).mean() / 
            metrics['portfolio_volatility'].rolling(252).mean() * np.sqrt(252)
        )
        
        # Drawdown
        cumulative_returns = (1 + metrics['portfolio_return']).cumprod()
        running_max = cumulative_returns.expanding().max()
        metrics['drawdown'] = (cumulative_returns - running_max) / running_max
        
        # Correlación promedio
        correlation_matrix = returns_df.corr()
        avg_correlation = (correlation_matrix.sum().sum() - len(correlation_matrix)) / (len(correlation_matrix) * (len(correlation_matrix) - 1))
        metrics['avg_correlation'] = avg_correlation
        
        return metrics
    
    def prepare_ml_features(self, df: pd.DataFrame, 
                           target_col: str = 'close',
                           lookback: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepara features para modelos de Machine Learning
        
        Args:
            df: DataFrame procesado
            target_col: Columna objetivo
            lookback: Ventana de lookback para features
        
        Returns:
            X: Features array
            y: Target array
        """
        # Seleccionar features relevantes
        feature_cols = [col for col in df.columns if any(
            indicator in col for indicator in 
            ['SMA', 'EMA', 'RSI', 'ATR', 'vol', 'returns', 'zscore', 'signal']
        )]
        
        if not feature_cols:
            logger.warning("No se encontraron features para ML")
            return None, None
        
        # Crear matriz de features
        X = df[feature_cols].values
        
        # Crear target (predicción del siguiente período)
        y = df[target_col].shift(-1).values
        
        # Eliminar NaN
        mask = ~np.isnan(y)
        X = X[mask]
        y = y[mask]
        
        # Normalizar features
        X = self.scaler.fit_transform(X)
        
        logger.info(f"Features ML preparados: X shape={X.shape}, y shape={y.shape}")
        return X, y
    
    def detect_market_regime(self, df: pd.DataFrame) -> pd.Series:
        """
        Detecta el régimen de mercado usando Hidden Markov Models
        
        Returns:
            Serie con etiquetas de régimen (0: bear, 1: neutral, 2: bull)
        """
        if 'log_returns' not in df.columns:
            return pd.Series(index=df.index, data=1)  # Neutral por defecto
        
        returns = df['log_returns'].dropna().values.reshape(-1, 1)
        
        # Usar clustering simple para detectar regímenes
        # (HMM requiere librería adicional hmmlearn)
        from sklearn.cluster import KMeans
        
        # Features para clustering
        features = np.column_stack([
            returns,
            df['realized_vol_20'].fillna(0).values[-len(returns):],
            df['skew_20'].fillna(0).values[-len(returns):]
        ])
        
        # Clustering en 3 regímenes
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        regimes = kmeans.fit_predict(features)
        
        # Ordenar clusters por retorno promedio
        regime_returns = [(i, returns[regimes == i].mean()) for i in range(3)]
        regime_returns.sort(key=lambda x: x[1])
        
        # Mapear a bear/neutral/bull
        regime_map = {regime_returns[0][0]: 0,  # Bear
                     regime_returns[1][0]: 1,  # Neutral
                     regime_returns[2][0]: 2}  # Bull
        
        regimes_mapped = pd.Series(
            [regime_map[r] for r in regimes],
            index=df.index[-len(regimes):]
        )
        
        # Rellenar índice completo
        result = pd.Series(index=df.index, data=1)
        result.loc[regimes_mapped.index] = regimes_mapped
        
        return result
    
    def calculate_risk_metrics(self, df: pd.DataFrame, 
                              confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Calcula métricas de riesgo avanzadas
        
        Args:
            df: DataFrame con datos procesados
            confidence_level: Nivel de confianza para VaR/CVaR
        """
        if 'log_returns' not in df.columns:
            return {}
        
        returns = df['log_returns'].dropna()
        
        metrics = {
            'volatility_annual': returns.std() * np.sqrt(252),
            'sharpe_ratio': returns.mean() / returns.std() * np.sqrt(252) if returns.std() != 0 else 0,
            'sortino_ratio': returns.mean() / returns[returns < 0].std() * np.sqrt(252) if len(returns[returns < 0]) > 0 else 0,
            'max_drawdown': self._calculate_max_drawdown(df['close']) if 'close' in df.columns else 0,
            'var_95': np.percentile(returns, (1 - confidence_level) * 100),
            'cvar_95': returns[returns <= np.percentile(returns, (1 - confidence_level) * 100)].mean(),
            'calmar_ratio': 0,  # Se calculará después
            'omega_ratio': 0,  # Se calculará después
            'tail_ratio': abs(np.percentile(returns, 95) / np.percentile(returns, 5)) if np.percentile(returns, 5) != 0 else 0
        }
        
        # Calmar Ratio
        if metrics['max_drawdown'] != 0:
            metrics['calmar_ratio'] = (returns.mean() * 252) / abs(metrics['max_drawdown'])
        
        # Omega Ratio
        threshold = 0
        gains = returns[returns > threshold] - threshold
        losses = threshold - returns[returns <= threshold]
        if losses.sum() != 0:
            metrics['omega_ratio'] = gains.sum() / losses.sum()
        
        return metrics
    
    @staticmethod
    def _calculate_max_drawdown(prices: pd.Series) -> float:
        """Calcula el drawdown máximo"""
        cumulative = (1 + prices.pct_change()).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def __del__(self):
        """Limpia los pools al destruir el objeto"""
        if hasattr(self, 'process_pool') and self.process_pool is not None:
            try:
                self.process_pool.shutdown(wait=False)
            except:
                pass
        
        if hasattr(self, 'thread_pool') and self.thread_pool is not None:
            try:
                self.thread_pool.shutdown(wait=False)
            except:
                pass

# Instancia singleton global
data_processor = DataProcessor()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL PROCESADOR DE DATOS ===")
    
    # Crear datos de prueba
    dates = pd.date_range('2023-01-01', periods=500, freq='D')
    test_df = pd.DataFrame({
        'open': np.random.randn(500).cumsum() + 100,
        'high': np.random.randn(500).cumsum() + 101,
        'low': np.random.randn(500).cumsum() + 99,
        'close': np.random.randn(500).cumsum() + 100,
        'volume': np.random.randint(1000000, 10000000, 500)
    }, index=dates)
    
    test_df['adjusted_close'] = test_df['close']
    
    print(f"\n📊 Datos de entrada: {test_df.shape}")
    print(test_df.head())
    
    # Procesar datos
    print("\n⚙️ Procesando datos con todos los núcleos de CPU...")
    processed = data_processor.process_price_data(test_df)
    
    print(f"\n📈 Datos procesados: {processed.shape}")
    print(f"Columnas generadas: {list(processed.columns)[:10]}...")
    
    # Calcular métricas de riesgo
    print("\n📊 Métricas de riesgo:")
    risk_metrics = data_processor.calculate_risk_metrics(processed)
    for metric, value in risk_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Detectar régimen de mercado
    print("\n🎯 Detección de régimen de mercado:")
    regimes = data_processor.detect_market_regime(processed)
    regime_counts = regimes.value_counts()
    print(f"  Bear: {regime_counts.get(0, 0)} días")
    print(f"  Neutral: {regime_counts.get(1, 0)} días")
    print(f"  Bull: {regime_counts.get(2, 0)} días")
# Fichero: src/gui/dashboard.py
"""
Dashboard interactivo principal para Proyecto Quimera.
Interfaz web completa con visualización en tiempo real y control de estrategias.
Utiliza Streamlit para crear una aplicación web profesional y funcional.
"""

# -----------------------------------------------------------------------------
# 1. IMPORTACIONES
# -----------------------------------------------------------------------------
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import logging
import warnings
import sys
from pathlib import Path
import traceback
from dataclasses import asdict
import os
from enum import Enum

# Definir los enums que faltan:
class SignalType(Enum):
    BUY = 1
    SELL = -1
    HOLD = 0

class RiskLevel(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    EXTREME = 4

# --- Asegurar que el path del proyecto esté disponible ---
try:
    # Esta lógica asume que el dashboard está en /src/gui/
    project_root = Path(__file__).resolve().parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # --- Importaciones de módulos del Proyecto Quimera ---
    from src.core.config_manager import config_manager, TradingConfig
    from src.data.fetcher import data_fetcher
    from src.data.processor import data_processor
    from src.strategies.advanced_strategies import create_advanced_strategy, STRATEGY_REGISTRY
    from src.risk.manager import risk_manager, Position
    from src.analysis.statistical import statistical_analysis
    from src.analysis.network import network_analysis
    from src.analysis.econophysics import econophysics_analysis
    from src.backtesting.engine import BacktestEngine, BacktestConfig, BacktestResults, BacktestVisualizer

except ImportError as e:
    st.error(f"❌ Error crítico al importar módulos: {e}")
    st.error("Asegúrate de que la estructura de directorios sea correcta y que todas las dependencias estén instaladas.")
    st.code(f"Ruta del proyecto intentada: {project_root}\nPython sys.path: {sys.path}")
    st.stop()

# -----------------------------------------------------------------------------
# 2. CONFIGURACIÓN INICIAL DEL DASHBOARD
# -----------------------------------------------------------------------------

# --- Configuración de la página de Streamlit ---
st.set_page_config(
    page_title="Proyecto Quimera - Dashboard de Trading",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://www.google.com/search?q=proyecto+quimera+ayuda',
        'Report a bug': "https://www.google.com/search?q=proyecto+quimera+reportar+bug",
        'About': "# Proyecto Quimera \n Sistema Avanzado de Trading Algorítmico con IA."
    }
)

# --- Estilos CSS personalizados ---
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #1E3A8A; text-align: center; margin-bottom: 2rem; }
    .stMetric { background-color: #F9FAFB; border: 1px solid #E5E7EB; border-radius: 0.5rem; padding: 1rem; }
</style>
""", unsafe_allow_html=True)

# --- Inicialización del Logger y supresión de warnings ---
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# 3. CLASE PRINCIPAL DEL DASHBOARD
# -----------------------------------------------------------------------------
class TradingDashboard:
    """
    Clase que encapsula toda la lógica y la renderización del dashboard.
    """
    
    def __init__(self):
        """
        Constructor: Inicializa el estado de la sesión y carga la configuración.
        """
        if 'initialized' not in st.session_state:
            st.session_state.initialized = True
            st.session_state.page = 'overview'
            st.session_state.current_strategy = None
            st.session_state.live_trading = False
            
            # Almacén de datos y resultados
            st.session_state.portfolio_data = {}
            st.session_state.backtest_results = None
            st.session_state.analysis_results = {}
            
            # Estado del portfolio
            st.session_state.portfolio_state = {
                'cash': config_manager.config.initial_capital,
                'positions': {},
                'history': pd.DataFrame(columns=['value']).rename_axis('date')
            }
            
            st.session_state.last_update = None
            # CORRECCIÓN: Añadir estado para la conexión de la API
            st.session_state.api_status = None # Puede ser 'OK', 'ERROR', o None
            
            logger.info("Estado de la sesión inicializado.")
        
        try:
            self.config = config_manager.config
            self.visualizer = BacktestVisualizer()
        except Exception as e:
            st.error(f"❌ Error fatal al cargar la configuración del sistema: {e}")
            logger.critical(f"No se pudo cargar la configuración: {e}", exc_info=True)
            st.stop()

    def run(self):
        """
        Ejecuta el ciclo principal del dashboard, renderizando la página seleccionada
        o manejando el estado de fallo de carga de datos.
        """
        st.markdown('<h1 class="main-header">🚀 Proyecto Quimera</h1>', unsafe_allow_html=True)
        self.render_sidebar()

        # NUEVO: Comprobar si hay un estado de fallo de carga de datos
        if 'failed_tickers' in st.session_state and st.session_state.failed_tickers:
            self._handle_data_loading_failure()
            return # Detener la ejecución normal del dashboard

        # Cargar datos al inicio si es la primera vez que se ejecuta
        if st.session_state.last_update is None:
            self.refresh_data()
            # Si refresh_data encontró errores, el rerun se encargará de mostrar el manejador de fallos
            if 'failed_tickers' in st.session_state and st.session_state.failed_tickers:
                st.rerun()

        page = st.session_state.get('page', 'overview')
        
        page_map = {
            'overview': self.render_overview,
            'portfolio': self.render_portfolio,
            'strategies': self.render_strategies,
            'backtesting': self.render_backtesting,
            'risk': self.render_risk_management,
            'analysis': self.render_market_analysis,
            'settings': self.render_settings,
        }
        
        if page in page_map:
            page_map[page]()
        else:
            self.render_overview()


    def _handle_data_loading_failure(self):
        """
        Muestra una interfaz de error cuando los datos críticos no se pueden cargar,
        y ofrece opciones al usuario.
        """
        failed_tickers = st.session_state.failed_tickers
        st.error(f"**Error Crítico de Carga de Datos**", icon="🔥")
        st.markdown(f"""
        No se pudieron obtener o procesar los datos para los siguientes tickers, que son esenciales para el funcionamiento del sistema:
        
        **Tickers fallidos:** `{', '.join(failed_tickers)}`
        
        Esto puede deberse a un problema con la API, un ticker incorrecto o un problema de conexión. La aplicación no puede continuar de forma segura sin estos datos.
        """)

        st.markdown("#### ¿Qué deseas hacer?")
        
        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔄 Reintentar Carga Completa", use_container_width=True, type="primary"):
                # Limpiar el estado de fallo y reintentar
                del st.session_state.failed_tickers
                st.rerun() # Esto provocará una nueva llamada a refresh_data()

        with col2:
            if st.button("👍 Continuar con Datos Parciales", use_container_width=True):
                # Actualizar la configuración de la sesión para usar solo los tickers exitosos
                successful_tickers = [t for t in self.config.portfolio_tickers if t not in failed_tickers]
                
                if not successful_tickers:
                    st.error("No hay ningún ticker con datos exitosos para continuar.")
                    time.sleep(3)
                else:
                    st.session_state.active_tickers = successful_tickers
                    st.toast(f"Continuando la sesión solo con {len(successful_tickers)} tickers.", icon="✅")
                    # Limpiar el estado de fallo para proceder
                    del st.session_state.failed_tickers
                    st.rerun()

    def render_sidebar(self):
        """
        Renderiza la barra lateral de navegación y el panel de estado del sistema.
        """
        with st.sidebar:
            try:
                logo_path = project_root / "static" / "img" / "logo.png"
                if logo_path.exists():
                    st.image(str(logo_path), width='stretch')
                else:
                    st.markdown("### 🚀 Proyecto Quimera")
            except Exception:
                st.markdown("### 🚀 Proyecto Quimera")

            st.markdown("---")
            
            st.markdown("### 🧭 Navegación")
            pages = {
                'overview': '🏠 Vista General',
                'portfolio': '💼 Portfolio',
                'strategies': '🎯 Estrategias',
                'backtesting': '📈 Backtesting',
                'risk': '⚠️ Gestión de Riesgo',
                'analysis': '🔬 Análisis de Mercado',
                'settings': '⚙️ Configuración'
            }
            
            for page_id, page_name in pages.items():
                if st.button(page_name, key=f"nav_{page_id}", width='stretch'):
                    st.session_state.page = page_id
            
            st.markdown("---")
            
            st.markdown("### ⚙️ Control del Sistema")
            if st.button("▶️ Iniciar Trading" if not st.session_state.live_trading else "⏸️ Pausar Trading", width='stretch'):
                st.session_state.live_trading = not st.session_state.live_trading
                status_msg = "iniciado" if st.session_state.live_trading else "pausado"
                st.toast(f"El trading en vivo ha sido {status_msg}.", icon="✅" if st.session_state.live_trading else "⏸️")

            status_color = "green" if st.session_state.live_trading else "orange"
            st.markdown(f"**Estado:** <span style='color:{status_color};'>{'● Activo' if st.session_state.live_trading else '● Inactivo'}</span>", unsafe_allow_html=True)
            
            if st.button("🔄 Actualizar Datos Ahora", width='stretch', type="primary"):
                self.refresh_data()
            
            if st.session_state.last_update:
                time_since_update = (datetime.now() - st.session_state.last_update).total_seconds()
                st.info(f"Última actualización: hace {int(time_since_update)} segundos.")
            else:
                st.warning("Datos no cargados.")
            
            st.markdown("---")

            st.write(f"API Key Cargada: {config_manager.api_key is not None}")
            st.markdown("### ℹ️ Información del Sistema")
            st.markdown(f"**CPU Cores:** {config_manager.num_cores}")
            st.markdown(f"**API Key:** {'✅ Configurada' if config_manager.api_key else '❌ No encontrada'}")

            # CORRECCIÓN: Añadir indicador de estado de la API
            if st.session_state.api_status == 'OK':
                st.markdown(f"**Conexión API:** <span style='color:green;'>● Conectado</span>", unsafe_allow_html=True)
            elif st.session_state.api_status == 'ERROR':
                st.markdown(f"**Conexión API:** <span style='color:red;'>● Error de Conexión</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"**Conexión API:** ● Sin verificar")

            st.markdown(f"**Versión:** 2.2.0 (Con Verificación de API)")


    def render_overview(self):
        """
        Renderiza la página de "Vista General", mostrando un resumen funcional
        del estado del portfolio y la actividad reciente.
        """
        st.subheader("Resumen del Rendimiento y Estado del Portfolio")

        if not st.session_state.portfolio_data:
            st.warning("No hay datos de mercado. Por favor, actualiza los datos desde la barra lateral para ver el resumen.")
            return

        # --- Métricas Principales ---
        col1, col2, col3, col4 = st.columns(4)
        portfolio_value, pnl_metrics = self._calculate_portfolio_metrics()
        
        col1.metric("Valor del Portfolio", f"${portfolio_value:,.2f}", f"{pnl_metrics['total_return_pct']:.2%}")
        col2.metric("P&L Diario", f"${pnl_metrics['daily_pnl']:,.2f}", f"{pnl_metrics['daily_pnl_pct']:.2f}%")
        col3.metric("Sharpe Ratio (Anual)", f"{pnl_metrics['sharpe_ratio']:.2f}")
        col4.metric("Max Drawdown", f"{pnl_metrics['max_drawdown']:.2%}", delta_color="inverse")
        
        st.markdown("---")
        
        # --- Gráficos Principales ---
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown("#### 📈 Evolución del Portfolio")
            st.plotly_chart(self._create_equity_curve_chart(), width='stretch')
        with col2:
            st.markdown("#### 📊 Composición de Activos")
            st.plotly_chart(self._create_allocation_chart(portfolio_value), width='stretch')
        
        # --- Posiciones Actuales ---
        st.markdown("#### 💼 Posiciones Abiertas")
        positions_df = self._get_current_positions_df()
        if not positions_df.empty:
            st.dataframe(
                positions_df,
                width='stretch',
                hide_index=True,
                column_config={
                    "Cantidad": st.column_config.NumberColumn(format="%.4f"),
                    "Valor": st.column_config.NumberColumn(format="$%.2f"),
                    "P&L": st.column_config.NumberColumn(format="$%.2f"),
                    "Precio Entrada": st.column_config.NumberColumn(format="$%.2f"),
                    "Precio Actual": st.column_config.NumberColumn(format="$%.2f"),
                    "P&L %": st.column_config.ProgressColumn(
                        "P&L %", format="%.2f%%", min_value=-50, max_value=50,
                    ),
                }
            )
        else:
            st.info("No hay posiciones abiertas actualmente.")

    def render_portfolio(self):
        """
        Renderiza la página de "Portfolio" para análisis detallado y optimización.
        """
        st.subheader("Análisis Detallado y Optimización del Portfolio")
        if not st.session_state.portfolio_data:
            st.warning("No hay datos de mercado para analizar el portfolio. Por favor, actualiza los datos.")
            return

        # --- Pestañas de Análisis de Portfolio ---
        tabs = st.tabs(["📊 Composición y Métricas", "🎯 Optimización de la Asignación", "🔄 Rebalanceo"])

        with tabs[0]:
            st.markdown("#### Composición Actual del Portfolio")
            portfolio_value, _ = self._calculate_portfolio_metrics()
            positions_df = self._get_current_positions_df()
            
            col1, col2 = st.columns([2, 3])
            with col1:
                st.plotly_chart(self._create_allocation_chart(portfolio_value, detailed=True), width='stretch')
            with col2:
                st.dataframe(positions_df, width='stretch', hide_index=True)

            st.markdown("#### Matriz de Correlación")
            with st.spinner("Calculando matriz de correlación..."):
                fig = self._create_correlation_heatmap()
                st.plotly_chart(fig, width='stretch')

        with tabs[1]:
            st.markdown("#### Optimización de la Asignación de Activos")
            with st.form("optimization_form"):
                c1, c2, c3 = st.columns(3)
                method = c1.selectbox("Método de Optimización", ["Markowitz (Max Sharpe)", "Risk Parity (ERC)", "CVaR Mínimo"])
                target_return = c2.slider("Retorno Objetivo Anual (%)", 5, 40, 15) if "Markowitz" in method else 0
                submitted = c3.form_submit_button("🚀 Optimizar", width='stretch', type="primary")
            
            if submitted:
                with st.spinner(f"Optimizando portfolio con el método '{method}'..."):
                    weights = self._optimize_portfolio(method, target_return / 100)
                    if weights:
                        st.session_state.target_weights = weights
                        st.success("Optimización completada.")
                    else:
                        st.error("No se pudo completar la optimización.")
            
            if 'target_weights' in st.session_state:
                st.markdown("##### Asignación Objetivo")
                target_df = pd.DataFrame(list(st.session_state.target_weights.items()), columns=['Símbolo', 'Peso'])
                target_df['Peso (%)'] = target_df['Peso'] * 100
                st.dataframe(target_df[['Símbolo', 'Peso (%)']], width='stretch', hide_index=True,
                    column_config={"Peso (%)": st.column_config.BarChartColumn("Peso Objetivo (%)", y_min=0, y_max=100)})

        with tabs[2]:
            st.markdown("#### Rebalanceo del Portfolio")
            if 'target_weights' not in st.session_state:
                st.info("Primero debes optimizar el portfolio en la pestaña anterior para definir una asignación objetivo.")
            else:
                st.markdown("##### Desviaciones de la Asignación Objetivo")
                comparison_df = self._get_allocation_comparison_df()
                st.dataframe(comparison_df, width='stretch', hide_index=True)

                max_deviation = comparison_df['Desviación (%)'].abs().max()
                if max_deviation > 5.0: # Umbral de rebalanceo del 5%
                    st.warning(f"La desviación máxima ({max_deviation:.2f}%) supera el umbral. Se recomienda rebalancear.")
                    if st.button("⚖️ Ejecutar Rebalanceo", width='stretch', type="primary"):
                        self._execute_rebalancing(st.session_state.target_weights)
                else:
                    st.success("✅ La asignación actual está alineada con el objetivo. No se requiere rebalanceo.")

# Fichero: src/gui/dashboard.py (continuación)

    def render_strategies(self):
        """
        Renderiza la página de "Gestión de Estrategias", permitiendo al
        usuario seleccionar, configurar, activar y visualizar señales.
        """
        st.subheader("Gestión y Configuración de Estrategias de Trading")
        
        # --- Selector de Estrategia ---
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            available_strategies = list(STRATEGY_REGISTRY.keys())
            selected_strategy = st.selectbox(
                "Seleccionar Estrategia", available_strategies,
                help="Elige la estrategia algorítmica a ejecutar."
            )
        with col2:
            all_tickers = sorted(list(st.session_state.portfolio_data.keys()))
            default_tickers = self.config.portfolio_tickers
            # Asegurarse de que los tickers por defecto existan en los datos cargados
            valid_defaults = [t for t in default_tickers if t in all_tickers]
            symbols = st.multiselect(
                "Símbolos a Operar",
                options=all_tickers,
                default=valid_defaults,
                help="Selecciona los activos sobre los que operará la estrategia."
            )
        with col3:
            st.write("") # Espaciador para alinear el botón
            if st.button("🚀 Activar Estrategia", width='stretch', type="primary"):
                self._activate_strategy(selected_strategy, symbols)
        
        st.markdown("---")
        
        # --- Estado de la Estrategia Activa ---
        if st.session_state.current_strategy:
            strategy = st.session_state.current_strategy
            st.markdown("### 📊 Estrategia Activa")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Estrategia", strategy.name)
            col2.metric("Símbolos", f"{len(strategy.symbols)} activos")
            col3.metric("Señales Generadas", len(strategy.signal_history))

            with col4:
                st.write("")
                if st.button("⏹️ Detener Estrategia", width='stretch'):
                    st.session_state.current_strategy = None
                    st.toast("Estrategia detenida.", icon="🛑")
                    st.rerun()

            # --- Visualización de Señales de la Estrategia Activa ---
            st.markdown("#### 📡 Señales Recientes Generadas")
            if st.button("🔄 Generar Nuevas Señales", width='stretch'):
                with st.spinner("La estrategia está analizando el mercado..."):
                    signals = strategy.generate_signals(st.session_state.portfolio_data)
                    strategy.signal_history.extend(signals) # Añadir nuevas señales al historial
                    st.toast(f"{len(signals)} nuevas señales generadas.", icon="💡")

            if strategy.signal_history:
                # Mostrar las últimas 15 señales
                signals_df = pd.DataFrame([s.to_dict() for s in reversed(strategy.signal_history[-15:])])
                signals_df['timestamp'] = pd.to_datetime(signals_df['timestamp'])
                # Mapear valores de enums a strings para mejor visualización
                signals_df['signal_type'] = signals_df['signal_type'].apply(lambda x: SignalType(x).name)
                signals_df['risk_level'] = signals_df['risk_level'].apply(lambda x: RiskLevel(x).name)

                st.dataframe(
                    signals_df[['timestamp', 'symbol', 'signal_type', 'confidence', 'predicted_return', 'risk_level']],
                    width='stretch', hide_index=True,
                    column_config={
                        "timestamp": st.column_config.DatetimeColumn("Fecha y Hora", format="YYYY-MM-DD HH:mm:ss"),
                        "confidence": st.column_config.ProgressColumn("Confianza", format="%.2f", min_value=0, max_value=1),
                        "predicted_return": st.column_config.NumberColumn("Retorno Pred.", format="%.4f")
                    }
                )
            else:
                st.info("Aún no se han generado señales con la estrategia activa.")

        else:
            st.info("ℹ️ No hay ninguna estrategia activa. Por favor, selecciona y activa una para empezar.")
            
    def render_backtesting(self):
        """
        Renderiza la página de "Backtesting", donde los usuarios pueden
        configurar y ejecutar simulaciones de estrategias.
        """
        st.subheader("Simulación y Evaluación de Estrategias Históricas")
        
        with st.form(key='backtest_form'):
            st.markdown("#### Parámetros de la Simulación")
            
            c1, c2, c3 = st.columns(3)
            with c1:
                start_date = st.date_input("Fecha de Inicio", datetime.now() - timedelta(days=730))
                end_date = st.date_input("Fecha de Fin", datetime.now())
                initial_capital = st.number_input("Capital Inicial ($)", 1000, 10000000, 100000, 10000)
            with c2:
                strategy_type = st.selectbox("Estrategia a Probar", list(STRATEGY_REGISTRY.keys()))
                all_tickers = sorted(list(st.session_state.portfolio_data.keys()))
                symbols = st.multiselect("Símbolos", all_tickers, all_tickers[:4])
                commission = st.slider("Comisión (%)", 0.0, 0.5, 0.1, 0.01) / 100
            with c3:
                slippage = st.slider("Slippage (%)", 0.0, 0.5, 0.05, 0.01) / 100
                position_sizing = st.selectbox("Método de Sizing", ['kelly', 'fixed', 'risk_parity', 'equal'])
                risk_management = st.toggle("Activar Gestión de Riesgo", value=True)
            
            submitted = st.form_submit_button("🚀 Ejecutar Backtest", width='stretch', type="primary")

        if submitted:
            if not symbols:
                st.error("Por favor, selecciona al menos un símbolo para el backtest.")
            else:
                config = BacktestConfig(
                    initial_capital=initial_capital,
                    commission=commission,
                    slippage=slippage,
                    start_date=pd.to_datetime(start_date),
                    end_date=pd.to_datetime(end_date),
                    position_sizing_method=position_sizing,
                    risk_management=risk_management
                )
                self._run_backtest(strategy_type, symbols, config)

        # --- Visualización de Resultados ---
        if st.session_state.backtest_results:
            st.markdown("---")
            st.markdown("### 📊 Resultados del Backtest")
            results = st.session_state.backtest_results
            
            # Mostrar métricas clave en formato de tarjeta
            res_cols = st.columns(4)
            res_cols[0].metric("Retorno Total", f"{results.total_return:.2%}")
            res_cols[1].metric("Sharpe Ratio", f"{results.sharpe_ratio:.2f}")
            res_cols[2].metric("Max Drawdown", f"{results.max_drawdown:.2%}", delta_color="inverse")
            res_cols[3].metric("Win Rate", f"{results.win_rate:.1%}")

            # Usar el visualizador para generar el gráfico completo
            fig = self.visualizer.plot_results(results, show_trades=True)
            st.plotly_chart(fig, width='stretch')
            
            with st.expander("Ver Tabla de Trades y Métricas Detalladas"):
                st.markdown("#### Métricas Completas")
                # Convertir dataclass a dict para mostrarlo fácilmente
                metrics_dict = asdict(results)
                # Excluir objetos grandes
                metrics_to_show = {k: v for k, v in metrics_dict.items() if not isinstance(v, (pd.DataFrame, pd.Series))}
                st.json(metrics_to_show)

                st.markdown("#### Historial de Trades")
                st.dataframe(results.trades, width='stretch')

# Fichero: src/gui/dashboard.py (continuación)

    def render_risk_management(self):
        """
        Renderiza la página de "Gestión de Riesgo", con métricas clave,
        límites y herramientas de stress testing.
        """
        st.subheader("Análisis y Control de Riesgo del Portfolio")

        if not st.session_state.portfolio_data:
            st.warning("Se necesitan datos de mercado para el análisis de riesgo.")
            return

        # --- Generar Reporte de Riesgo ---
        with st.spinner("Calculando métricas de riesgo del portfolio..."):
            portfolio_value, _ = self._calculate_portfolio_metrics()
            positions_df = self._get_current_positions_df()
            
            # Convertir DataFrame a lista de objetos `Position` para el risk_manager
            positions_list = [
                Position(
                    symbol=row['Símbolo'],
                    quantity=row['Cantidad'],
                    entry_price=row['Precio Entrada'],
                    current_price=row['Precio Actual'],
                    entry_time=datetime.now(), # Placeholder
                    position_type='long' if row['Cantidad'] > 0 else 'short',
                    stop_loss=0, # Placeholder
                    take_profit=0  # Placeholder
                ) for _, row in positions_df.iterrows()
            ]
            risk_report = risk_manager.generate_risk_report(
                positions_list,
                st.session_state.portfolio_data,
                portfolio_value
            )
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 📉 Métricas de Riesgo Clave")
            metrics = risk_report.get('risk_metrics', {})
            if metrics:
                st.metric("VaR 95% (Diario)", f"{metrics.get('var_95', 0):.2%}", delta_color="inverse")
                st.metric("CVaR 95% (Diario)", f"{metrics.get('cvar_95', 0):.2%}", delta_color="inverse")
                st.metric("Volatilidad Anualizada", f"{metrics.get('volatility', 0):.2%}")
            else:
                st.info("No se pudieron calcular las métricas de riesgo.")
            
        with col2:
            st.markdown("#### 📊 Límites del Portfolio")
            limits = risk_report.get('risk_limits', {})
            if limits:
                max_pos_size = limits.get('max_position_size', {})
                max_var = limits.get('max_portfolio_var', {})
                
                st.progress(max_pos_size.get('current', 0) / max_pos_size.get('limit', 1),
                            text=f"Exposición Máx. por Posición: {max_pos_size.get('current', 0):.1%}")
                st.progress(max_var.get('current', 0) / max_var.get('limit', 1),
                            text=f"VaR del Portfolio: {max_var.get('current', 0):.1%}")
            
            if risk_report.get('recommendations'):
                for rec in risk_report['recommendations']:
                    st.warning(f"**Recomendación:** {rec}")

        st.markdown("---")
        
        # --- Stress Testing ---
        st.markdown("### 🔥 Pruebas de Estrés (Stress Testing)")
        c1, c2 = st.columns([3, 1])
        with c1:
            scenario = st.selectbox(
                "Seleccionar Escenario de Crisis Histórica",
                list(risk_manager.stress_tester.scenarios.keys()),
                key="stress_test_scenario"
            )
        with c2:
            st.write("")
            if st.button("💥 Ejecutar Test", width='stretch', type="primary"):
                with st.spinner(f"Simulando impacto de '{scenario}'..."):
                    stress_results = risk_manager.stress_tester.run_stress_test(
                        positions_list, st.session_state.portfolio_data, scenario
                    )
                    st.session_state.analysis_results['stress_test'] = stress_results

        if 'stress_test' in st.session_state.analysis_results:
            results = st.session_state.analysis_results['stress_test']
            scenario_result = results.get(scenario, {})
            st.markdown(f"#### Resultados para: **{scenario_result.get('scenario_name', '')}**")
            
            loss_pct = scenario_result.get('portfolio_loss_pct', 0)
            stressed_var = scenario_result.get('stressed_var', 0)
            
            c1, c2 = st.columns(2)
            c1.metric("Pérdida Estimada del Portfolio", f"{loss_pct:.2%}", delta_color="inverse")
            c2.metric("VaR Bajo Estrés", f"{stressed_var:.2%}", delta_color="inverse")
            
            if 'position_impacts' in scenario_result and st.toggle("Mostrar impacto por posición"):
                impact_df = pd.DataFrame.from_dict(scenario_result['position_impacts'], orient='index')
                impact_df.index.name = "Símbolo"
                st.dataframe(impact_df, width='stretch')

    def render_market_analysis(self):
        """
        Renderiza la página de "Análisis de Mercado" con pestañas para
        diferentes análisis avanzados.
        """
        st.subheader("Análisis Profundo del Mercado y sus Dinámicas")

        analysis_tabs = st.tabs([
            "📊 **Análisis Estadístico**", 
            "🌐 **Análisis de Redes**", 
            "⚛️ **Análisis de Econofísica**", 
            "📈 **Análisis Técnico Individual**"
        ])
        
        with analysis_tabs[0]:
            self._render_statistical_analysis_tab()
        with analysis_tabs[1]:
            self._render_network_analysis_tab()
        with analysis_tabs[2]:
            self._render_econophysics_analysis_tab()
        with analysis_tabs[3]:
            self._render_technical_analysis_tab()

    def _render_statistical_analysis_tab(self):
        st.markdown("#### Análisis Estadístico y Econométrico")
        st.write("Evalúa la volatilidad, estacionariedad y regímenes del mercado.")
        
        tickers = self.config.portfolio_tickers
        if st.button("🔬 Ejecutar Análisis Estadístico Completo", key="run_stat_analysis"):
            with st.spinner("Realizando análisis estadístico en todos los activos..."):
                data_subset = {k: v for k, v in st.session_state.portfolio_data.items() if k in tickers}
                results = statistical_analysis.run_complete_analysis(data_subset)
                st.session_state.analysis_results['statistical'] = results
        
        if 'statistical' in st.session_state.analysis_results:
            results = st.session_state.analysis_results['statistical']
            st.success("Análisis completado.")
            
            regime_data = results.get('regimes', {})
            if regime_data and 'regime_names' in regime_data:
                current_regime_name = regime_data['regime_names'].get(f"regime_{regime_data['current_regime']}", "Desconocido")
                st.metric("Régimen de Mercado (Proxy)", current_regime_name)

            with st.expander("Ver detalles del análisis estadístico"):
                st.json(results, expanded=False)

    def _render_network_analysis_tab(self):
        """Renderiza la pestaña de análisis de redes con comprobación de datos."""
        st.markdown("#### Análisis de Redes Financieras")
        st.write("Modela las interacciones entre activos para identificar líderes e influencia.")
        
        if st.button("🕸️ Ejecutar Análisis de Red", key="run_net_analysis"):
            with st.spinner("Construyendo y analizando la red de activos..."):
                # CORRECCIÓN: Filtrar datos None antes de pasarlos al análisis
                valid_data = {
                    s: data['log_returns'] 
                    for s, data in st.session_state.portfolio_data.items()
                    if data is not None and 'log_returns' in data.columns
                }
                if len(valid_data) < 2:
                    st.error("Se necesitan datos de al menos 2 tickers para el análisis de red.")
                else:
                    returns_df = pd.DataFrame(valid_data).dropna()
                    results = network_analysis.generate_network_report(returns_df)
                    st.session_state.analysis_results['network'] = results

        if 'network' in st.session_state.analysis_results:
            # (El resto de la función para mostrar resultados permanece igual)
            results = st.session_state.analysis_results['network']
            st.success("Análisis de red completado.")

            st.plotly_chart(results['figures']['network'], use_container_width=True)
            with st.expander("Ver más visualizaciones y datos"):
                st.plotly_chart(results['figures']['correlation_heatmap'], use_container_width=True)
                st.plotly_chart(results['figures']['dendrogram'], use_container_width=True)
                st.json(results['analysis'], expanded=False)

    def _render_econophysics_analysis_tab(self):
        st.markdown("#### Análisis de Econofísica y Complejidad")
        st.write("Aplica conceptos de la física (caos, fractales) para entender la complejidad del mercado.")

        ticker = st.selectbox("Seleccionar activo para análisis de econofísica", self.config.portfolio_tickers)

        if st.button(f"⚛️ Ejecutar Análisis en {ticker}", key="run_econo_analysis"):
            with st.spinner(f"Calculando la complejidad de {ticker}..."):
                results = econophysics_analysis.run_complete_analysis(st.session_state.portfolio_data[ticker])
                st.session_state.analysis_results['econophysics'] = results

        if 'econophysics' in st.session_state.analysis_results:
            results = st.session_state.analysis_results['econophysics']
            st.success("Análisis de econofísica completado.")

            complexity = results.get('complexity_metrics', {})
            st.metric("Nivel de Complejidad", complexity.get('complexity_level', 'N/A'), f"Score: {complexity.get('total_complexity_score', 0):.2f}")
            
            chaos = results.get('chaos', {}).get('lyapunov', {})
            if chaos.get('is_chaotic'):
                st.error(f"⚠️ Caos Detectado: Horizonte de predicción limitado a {chaos.get('predictability_horizon', 0):.1f} días.")
            else:
                st.success("✅ Sistema Estable: No se detecta comportamiento caótico.")
            
            with st.expander("Ver visualizaciones y datos de econofísica"):
                phase_space = results.get('chaos', {}).get('phase_space', {})
                if 'embedded_matrix' in phase_space:
                    fig_phase = econophysics_analysis.visualization.plot_phase_space(phase_space['embedded_matrix'])
                    st.plotly_chart(fig_phase, width='stretch')
                
                mf_results = results.get('fractal', {}).get('multifractal', {})
                if 'q_values' in mf_results:
                     fig_mf = econophysics_analysis.visualization.plot_multifractal_spectrum(mf_results)
                     st.plotly_chart(fig_mf, width='stretch')

    def _render_technical_analysis_tab(self):
        """Renderiza la pestaña de análisis técnico con comprobación de datos."""
        st.markdown("#### Análisis Técnico por Activo")
        symbol = st.selectbox("Seleccionar Símbolo", self.config.portfolio_tickers, key="ta_symbol")
        
        if symbol:
            # CORRECCIÓN: Comprobar que los datos para el símbolo seleccionado son válidos
            df = st.session_state.portfolio_data.get(symbol)
            if df is not None and not df.empty:
                fig = self._create_technical_chart(df, symbol)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("##### Indicadores Actuales")
                indicators = self._get_current_indicators(df)
                cols = st.columns(len(indicators))
                for i, (key, value) in enumerate(indicators.items()):
                    cols[i].metric(key, value)
            else:
                st.error(f"No se pudieron cargar los datos para {symbol}. No es posible mostrar el análisis técnico.")

    def render_settings(self):
        """
        Renderiza una página de configuración exhaustiva con pestañas para un control detallado.
        """
        st.subheader("Centro de Control y Configuración del Sistema")
        
        current_config = config_manager.get_config_as_dict()

        with st.form("settings_form"):
            
            tabs = st.tabs([
                "**General y Portfolio** portfolios", 
                "**Gestión de Riesgo** risk", 
                "**Parámetros de Estrategias** brain", 
                "**Datos y Rendimiento** database"
            ])

            # --- Pestaña 1: General y Portfolio ---
            with tabs[0]:
                st.markdown("##### Configuración Principal del Portfolio")
                c1, c2 = st.columns(2)
                with c1:
                    initial_capital = st.number_input(
                        "Capital Inicial ($)", min_value=1000.0,
                        value=float(current_config.get('initial_capital', 100000.0)), step=1000.0,
                        help="Capital para simulaciones y cálculos de retorno."
                    )
                    market_proxy = st.text_input(
                        "Proxy del Mercado (Benchmark)",
                        value=current_config.get('market_proxy', 'SPY'),
                        help="Ticker usado como referencia del mercado (ej. SPY, QQQ)."
                    )
                with c2:
                    portfolio_tickers = st.text_area(
                        "Universo de Tickers del Portfolio (separados por comas)",
                        value=", ".join(current_config.get('portfolio_tickers', [])),
                        height=130,
                        help="Lista de símbolos de activos que el sistema considerará para operar."
                    )

            # --- Pestaña 2: Gestión de Riesgo ---
            with tabs[1]:
                st.markdown("##### Límites de Riesgo a Nivel de Portfolio")
                c1, c2 = st.columns(2)
                with c1:
                    max_drawdown = st.slider(
                        "Max Drawdown Permitido (%)", 5.0, 50.0,
                        current_config.get('max_drawdown', 0.15) * 100, 1.0,
                        help="Máxima pérdida acumulada permitida antes de una alerta o detención."
                    ) / 100
                    max_portfolio_var = st.slider(
                        "Value at Risk (VaR) Máximo del Portfolio (%)", 1.0, 10.0,
                        current_config.get('max_portfolio_var', 0.05) * 100, 0.5,
                        help="Máxima pérdida esperada en un día con un 95% de confianza."
                    ) / 100
                with c2:
                    max_leverage = st.number_input(
                        "Apalancamiento Máximo", min_value=1.0, max_value=5.0,
                        value=float(current_config.get('max_leverage', 2.0)), step=0.1
                    )
                
                st.markdown("##### Límites de Pérdida por Periodo")
                c1, c2, c3 = st.columns(3)
                daily_loss_limit = c1.slider("Límite de Pérdida Diaria (%)", 0.5, 10.0, current_config.get('daily_loss_limit', 0.02) * 100, 0.5) / 100
                weekly_loss_limit = c2.slider("Límite de Pérdida Semanal (%)", 1.0, 15.0, current_config.get('weekly_loss_limit', 0.05) * 100, 0.5) / 100
                monthly_loss_limit = c3.slider("Límite de Pérdida Mensual (%)", 2.0, 25.0, current_config.get('monthly_loss_limit', 0.10) * 100, 0.5) / 100
                
                st.markdown("##### Límites por Posición Individual")
                c1, c2 = st.columns(2)
                with c1:
                     max_position_exposure = st.slider(
                        "Exposición Máxima por Posición (%)", 1, 100,
                        int(current_config.get('max_position_exposure', 0.25) * 100)
                    ) / 100
                with c2:
                    stop_loss = st.slider("Stop Loss por Defecto (%)", 1.0, 20.0, current_config.get('stop_loss', 0.05) * 100, 0.5) / 100
                    take_profit = st.slider("Take Profit por Defecto (%)", 1.0, 50.0, current_config.get('take_profit', 0.15) * 100, 0.5) / 100

            # --- Pestaña 3: Parámetros de Estrategias ---
            with tabs[2]:
                st.markdown("##### Ajuste Fino de los Modelos de Estrategia")
                st.info("Estos parámetros afectan directamente el comportamiento de los algoritmos de IA.")
                
                with st.expander("**Estrategia de Reversión a la Media**"):
                    mean_reversion_zscore = st.slider(
                        "Umbral de Z-Score", 1.0, 3.5,
                        current_config.get('mean_reversion_zscore', 2.0), 0.1
                    )
                    mean_reversion_window = st.slider(
                        "Ventana de Lookback (días)", 10, 60,
                        current_config.get('mean_reversion_window', 20), 1
                    )

                with st.expander("**Estrategia de Momentum**"):
                    momentum_window = st.slider(
                        "Ventana de Momentum (días)", 10, 60,
                        current_config.get('momentum_window', 20), 1
                    )
                    momentum_use_lstm = st.toggle(
                        "Usar modelo LSTM (si no, usa Transformer)",
                        value=current_config.get('momentum_use_lstm', True)
                    )
                
                with st.expander("**Estrategia Basada en Redes**"):
                    network_correlation_threshold = st.slider(
                        "Umbral de Correlación para Conexión", 0.1, 0.9,
                        current_config.get('network_correlation_threshold', 0.6), 0.05
                    )

            # --- Pestaña 4: Datos y Rendimiento ---
            with tabs[3]:
                st.markdown("##### API y Gestión de Datos")
                c1, c2 = st.columns(2)
                with c1:
                    new_api_key = st.text_input("Nueva API Key de Alpha Vantage", type="password", help="Dejar en blanco para no cambiar.")
                with c2:
                    max_api_calls_per_minute = st.number_input(
                        "Máx. llamadas a la API por minuto", min_value=5, max_value=1200,
                        value=current_config.get('max_api_calls_per_minute', 25), step=5
                    )

                st.markdown("##### Caché y Rendimiento del Sistema")
                c1, c2 = st.columns(2)
                with c1:
                    cache_expiry = st.slider("Expiración de Caché (días)", 1, 30, current_config.get('cache_expiry_days', 1), 1)
                with c2:
                    use_multiprocessing = st.toggle(
                        "Usar Multiprocesamiento (Paralelización)",
                        value=current_config.get('use_multiprocessing', True),
                        help="Actívalo para usar todos los núcleos de la CPU en cálculos pesados. Desactívalo para depuración."
                    )

            # --- Botón de Guardado ---
            st.markdown("---")
            submitted = st.form_submit_button("💾 Guardar Toda la Configuración", use_container_width=True, type="primary")

            if submitted:
                updated_tickers = [ticker.strip().upper() for ticker in portfolio_tickers.split(',') if ticker.strip()]
                
                updates = {
                    'initial_capital': initial_capital, 'portfolio_tickers': updated_tickers, 'market_proxy': market_proxy.strip().upper(),
                    'max_position_exposure': max_position_exposure, 'max_drawdown': max_drawdown, 'stop_loss': stop_loss,
                    'take_profit': take_profit, 'max_portfolio_var': max_portfolio_var, 'max_leverage': max_leverage,
                    'daily_loss_limit': daily_loss_limit, 'weekly_loss_limit': weekly_loss_limit, 'monthly_loss_limit': monthly_loss_limit,
                    'mean_reversion_zscore': mean_reversion_zscore, 'mean_reversion_window': mean_reversion_window,
                    'momentum_window': momentum_window, 'momentum_use_lstm': momentum_use_lstm,
                    'network_correlation_threshold': network_correlation_threshold,
                    'cache_expiry_days': cache_expiry, 'max_api_calls_per_minute': max_api_calls_per_minute,
                    'use_multiprocessing': use_multiprocessing
                }
                
                success = config_manager.update_config(**updates)
                
                if new_api_key:
                    os.environ['ALPHA_VANTAGE_API_KEY'] = new_api_key
                    config_manager.api_key = new_api_key
                
                if success:
                    st.success("✅ Configuración guardada. La aplicación se recargará para aplicar los cambios.")
                    time.sleep(1) # Pequeña pausa para que el usuario vea el mensaje
                    st.rerun()
                else:
                    st.error("❌ No se pudo guardar la configuración.")

    # --------------------------------------------------------------------------
    # FUNCIONES AUXILIARES DE INTEGRACIÓN CON EL BACKEND
    # --------------------------------------------------------------------------

# Fichero: src/gui/dashboard.py (Función refresh_data reescrita)

    # Fichero: src/gui/dashboard.py (Función refresh_data corregida)

    def refresh_data(self):
        """
        Actualiza los datos del sistema, verificando primero la conexión a la API.
        """
        with st.spinner("Verificando conexión con la API y actualizando datos..."):
            try:
               
                if not config_manager.api_key:
                    st.error("No se ha configurado una API key. Ve a Configuración.")
                    st.session_state.api_status = 'ERROR'
                    return
                                
                # CORRECCIÓN: Realizar un health check a la API primero
                health_status = data_fetcher.health_check()
                if health_status.get('AlphaVantageSource', False):
                    st.session_state.api_status = 'OK'
                    logger.info("Conexión con Alpha Vantage API verificada exitosamente.")
                else:
                    st.session_state.api_status = 'ERROR'
                    st.error("Fallo en la conexión con la API de Alpha Vantage. Verifica tu clave de API o el estado del servicio.")
                    logger.error("Health check de Alpha Vantage API fallido.")
                    return # Detener la actualización si la API no está disponible

                # Si la conexión es exitosa, proceder con la carga de datos
                if 'failed_tickers' in st.session_state:
                    del st.session_state.failed_tickers

                tickers_to_fetch = self.config.portfolio_tickers + [self.config.market_proxy]
                raw_data = data_fetcher.get_batch_prices(list(set(tickers_to_fetch)), use_cache=False) # Forzar recarga
                
                successful_data = {k: v for k, v in raw_data.items() if v is not None and not v.empty}
                failed_tickers = [k for k in self.config.portfolio_tickers if k not in successful_data]

                if failed_tickers:
                    st.session_state.failed_tickers = failed_tickers
                    logger.error(f"Fallo al cargar datos para los tickers: {failed_tickers}")
                    st.rerun()
                    return

                st.session_state.portfolio_data = data_processor.process_portfolio_batch(successful_data)
                self._initialize_portfolio_state()
                st.session_state.last_update = datetime.now()
                st.toast("Datos actualizados exitosamente.", icon="✅")

            except Exception as e:
                st.error(f"Ocurrió un error inesperado durante la actualización: {e}")
                logger.error(f"Fallo crítico en refresh_data: {e}", exc_info=True)
                st.session_state.api_status = 'ERROR'
                st.session_state.failed_tickers = self.config.portfolio_tickers
                st.rerun()

    def _activate_strategy(self, strategy_type: str, symbols: list):
        """Crea, entrena e inicializa la estrategia seleccionada."""
        if not symbols:
            st.error("Debes seleccionar al menos un símbolo para activar la estrategia.")
            return

        with st.spinner(f"Activando y entrenando la estrategia '{strategy_type}'..."):
            try:
                strategy = create_advanced_strategy(strategy_type, symbols)
                training_data = {s: d for s, d in st.session_state.portfolio_data.items() if s in symbols}
                
                if training_data:
                    strategy.train_models(training_data)
                    st.session_state.current_strategy = strategy
                    st.success(f"Estrategia '{strategy_type}' activada y entrenada exitosamente.")
                else:
                    st.error("No se encontraron datos para los símbolos seleccionados. No se pudo entrenar la estrategia.")
            except Exception as e:
                st.error(f"Error al activar la estrategia: {e}")
                logger.error(f"Fallo al activar la estrategia: {e}", exc_info=True)
    
    def _run_backtest(self, strategy_type: str, symbols: list, config: BacktestConfig):
        """Ejecuta un backtest completo y almacena los resultados."""
        with st.spinner(f"Ejecutando backtest para la estrategia '{strategy_type}'..."):
            try:
                strategy = create_advanced_strategy(strategy_type, symbols)
                
                # Usar los datos ya cargados en la sesión para el período de backtesting
                data_for_backtest = {
                    s: df[(df.index >= config.start_date) & (df.index <= config.end_date)]
                    for s, df in st.session_state.portfolio_data.items() if s in symbols
                }
                
                engine = BacktestEngine()
                results = engine.run_backtest(strategy, data_for_backtest, config)
                st.session_state.backtest_results = results
                st.success("Backtest completado exitosamente.")
            except Exception as e:
                st.error(f"Ocurrió un error durante el backtest: {e}")
                logger.error(f"Fallo en _run_backtest: {e}", exc_info=True)
                st.session_state.backtest_results = None

    def _initialize_portfolio_state(self):
        """
        Inicializa las posiciones si es la primera carga de datos, manejando de forma robusta
        los posibles datos nulos o vacíos para cada ticker.
        """
        portfolio_state = st.session_state.portfolio_state
        
        # Solo inicializar si no hay posiciones y hay datos de mercado cargados
        if not portfolio_state['positions'] and st.session_state.portfolio_data:
            tickers_config = self.config.portfolio_tickers
            
            # Lista para tickers que sí se pudieron inicializar
            valid_tickers_for_init = []
            
            for ticker in tickers_config:
                # CORRECCIÓN Y ROBUSTEZ: Se añade una comprobación exhaustiva antes de usar los datos.
                # 1. ¿Existe el ticker en los datos?
                # 2. ¿Su valor no es None?
                # 3. ¿El DataFrame no está vacío?
                if (ticker in st.session_state.portfolio_data and 
                    st.session_state.portfolio_data[ticker] is not None and 
                    not st.session_state.portfolio_data[ticker].empty):
                    
                    valid_tickers_for_init.append(ticker)
                else:
                    # Notifica explícitamente sobre el ticker que falló
                    st.warning(f"⚠️ No se pudieron cargar o procesar los datos para el ticker '{ticker}'. Será omitido en la inicialización del portfolio.", icon="🚨")
                    logger.warning(f"Datos inválidos o nulos para el ticker '{ticker}' durante la inicialización del portfolio.")

            if not valid_tickers_for_init:
                st.error("No se pudieron inicializar posiciones para ningún ticker. Revisa la configuración o la conexión a la API.")
                return

            # Distribuir el capital inicial solo entre los tickers válidos
            initial_investment_per_ticker = portfolio_state['cash'] / len(valid_tickers_for_init)
            
            for ticker in valid_tickers_for_init:
                price_series = st.session_state.portfolio_data[ticker]['close']
                if not price_series.empty:
                    price = price_series.iloc[-1]
                    if price > 0:
                        quantity = initial_investment_per_ticker / price
                        portfolio_state['positions'][ticker] = {'quantity': quantity, 'avg_price': price}
                    else:
                        logger.warning(f"Precio inválido (cero o negativo) para {ticker}. No se inicializará la posición.")
                else:
                     logger.warning(f"Serie de precios vacía para {ticker}. No se inicializará la posición.")

            # Iniciar el historial de equidad
            history = pd.DataFrame(
                [{'value': self.config.initial_capital}],
                index=[pd.to_datetime(datetime.now().date())]
            )
            history.index.name = 'date'
            portfolio_state['history'] = history
            
    def _calculate_portfolio_metrics(self) -> tuple[float, dict]:
        """Calcula el valor del portfolio y las métricas de rendimiento a partir del estado guardado."""
        # Validación inicial
        if not st.session_state.portfolio_data:
                return 0, {
                    'total_return_pct': 0, 
                    'daily_pnl': 0, 
                    'daily_pnl_pct': 0, 
                    'sharpe_ratio': 0, 
                    'max_drawdown': 0
                }


        portfolio_state = st.session_state.portfolio_state
        positions_value = sum(
            pos['quantity'] * st.session_state.portfolio_data[symbol]['close'].iloc[-1]
            for symbol, pos in portfolio_state['positions'].items()
            if symbol in st.session_state.portfolio_data
        )
        total_value = portfolio_state['cash'] + positions_value
        
        # Actualiza el historial si es un nuevo día
        history = portfolio_state['history']
        today = pd.to_datetime(datetime.now().date())
        if not history.empty and today > history.index[-1]:
            new_entry = pd.DataFrame([{'value': total_value}], index=[today])
            portfolio_state['history'] = pd.concat([history, new_entry])

        returns = portfolio_state['history']['value'].pct_change().dropna()
        if returns.empty:
            return total_value, {'total_return_pct': 0, 'daily_pnl': 0, 'daily_pnl_pct': 0, 'sharpe_ratio': 0, 'max_drawdown': 0}
            
        daily_pnl = total_value - history['value'].iloc[-1] if len(history) > 1 else 0
        daily_pnl_pct = (daily_pnl / history['value'].iloc[-1]) * 100 if len(history) > 1 and history['value'].iloc[-1] != 0 else 0

        metrics = {
            'total_return_pct': (total_value / self.config.initial_capital) - 1,
            'daily_pnl': daily_pnl, 'daily_pnl_pct': daily_pnl_pct,
            'sharpe_ratio': (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0,
            'max_drawdown': ((returns + 1).cumprod().div((returns + 1).cumprod().cummax()) - 1).min()
        }
        return total_value, metrics

    def _get_current_positions_df(self) -> pd.DataFrame:
        """Genera un DataFrame detallado de las posiciones actuales."""
        positions_list = []
        for symbol, pos in st.session_state.portfolio_state['positions'].items():
            if symbol in st.session_state.portfolio_data:
                current_price = st.session_state.portfolio_data[symbol]['close'].iloc[-1]
                value = pos['quantity'] * current_price
                pnl = (current_price - pos['avg_price']) * pos['quantity']
                pnl_pct = (pnl / (pos['quantity'] * pos['avg_price'])) * 100 if pos['avg_price'] > 0 else 0
                positions_list.append({
                    "Símbolo": symbol, "Cantidad": pos['quantity'], "Precio Entrada": pos['avg_price'],
                    "Precio Actual": current_price, "Valor": value, "P&L": pnl, "P&L %": pnl_pct
                })
        return pd.DataFrame(positions_list)

    def _create_equity_curve_chart(self) -> go.Figure:
        history = st.session_state.portfolio_state['history']
        fig = go.Figure(data=go.Scatter(x=history.index, y=history['value'], mode='lines', fill='tozeroy'))
        fig.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20))
        return fig
        
    def _create_allocation_chart(self, portfolio_value: float, detailed: bool = False) -> go.Figure:
        positions_df = self._get_current_positions_df()
        if positions_df.empty: return go.Figure().update_layout(title_text="Sin posiciones")
            
        labels = positions_df['Símbolo'].tolist() + ['Efectivo']
        values = positions_df['Valor'].tolist() + [st.session_state.portfolio_state['cash']]
        
        fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.4, textinfo='percent+label' if not detailed else 'percent')])
        fig.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20), showlegend=detailed)
        return fig

    def _create_correlation_heatmap(self) -> go.Figure:
        """Crea un mapa de calor de correlaciones filtrando tickers inválidos."""
        # CORRECCIÓN: Filtrar items donde el valor (data) no es None
        valid_data = {
            s: data['log_returns'] 
            for s, data in st.session_state.portfolio_data.items() 
            if data is not None and 'log_returns' in data.columns
        }
        
        if len(valid_data) < 2:
            st.info("No hay suficientes datos válidos para calcular la correlación.")
            return go.Figure()

        returns_df = pd.DataFrame(valid_data).dropna()
        corr_matrix = returns_df.corr()
        fig = go.Figure(data=go.Heatmap(z=corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.columns, colorscale='RdBu', zmid=0))
        fig.update_layout(title="Matriz de Correlación de Retornos")
        return fig

    def _optimize_portfolio(self, method: str, target_return: float) -> dict:
        """Llama al backend de optimización y devuelve los pesos."""
        returns_df = pd.DataFrame({
            s: data['log_returns'] for s, data in st.session_state.portfolio_data.items()
        }).dropna()

        if method == "Markowitz (Max Sharpe)":
            mu = returns_df.mean() * 252
            S = returns_df.cov() * 252
            return risk_manager.optimizer.optimize_markowitz(mu, S, target_return=target_return if target_return > 0 else None)
        elif method == "Risk Parity (ERC)":
            S = returns_df.cov() * 252
            return risk_manager.optimizer.optimize_risk_parity(S)
        elif method == "CVAR Mínimo":
            return risk_manager.optimizer.optimize_cvar(returns_df, target_return=target_return if target_return > 0 else None)
        return {}

    def _get_allocation_comparison_df(self) -> pd.DataFrame:
        """Crea un DataFrame comparando la asignación actual con la objetivo."""
        target_weights = st.session_state.target_weights
        portfolio_value, _ = self._calculate_portfolio_metrics()
        positions_df = self._get_current_positions_df()
        current_alloc = {row['Símbolo']: row['Valor'] / portfolio_value for _, row in positions_df.iterrows()}
        
        comparison_data = []
        all_symbols = sorted(list(set(current_alloc.keys()) | set(target_weights.keys())))
        for symbol in all_symbols:
            current = current_alloc.get(symbol, 0) * 100
            target = target_weights.get(symbol, 0) * 100
            comparison_data.append({
                "Símbolo": symbol, "Actual (%)": current, "Objetivo (%)": target, "Desviación (%)": current - target
            })
        return pd.DataFrame(comparison_data)

    def _execute_rebalancing(self, target_weights: dict):
        st.toast("Órdenes de rebalanceo simuladas. Lógica de ejecución no implementada.", icon="⚖️")
        logger.info(f"Simulando rebalanceo a los siguientes pesos: {target_weights}")
        # Aquí iría la lógica para generar y enviar órdenes al broker
        
    def _create_technical_chart(self, df: pd.DataFrame, symbol: str) -> go.Figure:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)
        fig.add_trace(go.Candlestick(x=df.index, open=df['open'], high=df['high'], low=df['low'], close=df['close'], name='Precio'), row=1, col=1)
        if 'SMA_50' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name='SMA 50', line=dict(color='orange')), row=1, col=1)
        if 'SMA_200' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], name='SMA 200', line=dict(color='purple')), row=1, col=1)
        fig.add_trace(go.Bar(x=df.index, y=df['volume'], name='Volumen', marker_color='grey'), row=2, col=1)
        fig.update_layout(title_text=f'Análisis Técnico: {symbol}', xaxis_rangeslider_visible=False)
        return fig

    def _get_current_indicators(self, df: pd.DataFrame) -> dict:
        latest = df.iloc[-1]
        return {
            'RSI (14)': f"{latest.get('RSI_14', 0):.2f}",
            'SMA (50)': f"${latest.get('SMA_50', 0):.2f}",
            'ATR (14)': f"{latest.get('ATR_14', 0):.3f}",
            'Vol. (20d)': f"{latest.get('realized_vol_20', 0):.2%}"
        }

# -----------------------------------------------------------------------------
# 4. PUNTO DE ENTRADA PRINCIPAL
# -----------------------------------------------------------------------------
def main():
    """
    Función principal que instancia y ejecuta el dashboard.
    """
    try:
        dashboard = TradingDashboard()
        dashboard.run()
    except Exception as e:
        logger.critical(f"Error crítico en la ejecución del dashboard: {e}", exc_info=True)
        st.error(f"❌ Ocurrió un error fatal en la aplicación: {e}")
        st.code(traceback.format_exc())

if __name__ == "__main__":
    main()
# src/risk/manager.py
"""
Sistema avanzado de gestión de riesgo para trading algorítmico
Implementa múltiples medidas de riesgo, límites dinámicos y optimización de portfolio
Utiliza paralelización masiva para cálculos en tiempo real
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
import warnings

# Optimización y riesgo
from scipy.optimize import minimize, differential_evolution
from scipy.stats import norm, t, skew, kurtosis
from scipy import stats
import cvxpy as cp  # Para optimización convexa
from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt.hierarchical_portfolio import HRPOpt
import riskfolio as rp  # Librería avanzada de portfolio

# Machine Learning para riesgo
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
import lightgbm as lgb

# Cálculos paralelos
import numba
from numba import jit, prange

# Importar módulos del sistema
from src.core.config_manager import config_manager, data_cache, shared_process_pool
from src.strategies.base import TradingSignal, SignalType, RiskLevel


# Configuración
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

def calculate_drawdown_series(returns_array: np.ndarray) -> np.ndarray:
    """
    Calcula la serie de drawdown a partir de retornos acumulados.
    
    Args:
        returns_array: Array de retornos acumulados
        
    Returns:
        Array con los valores de drawdown
    """
    # Calcular el máximo acumulado hasta cada punto
    running_max = np.maximum.accumulate(returns_array)
    
    # Calcular el drawdown
    drawdown = (returns_array - running_max) / running_max
    
    return drawdown


def calculate_max_drawdown(prices: pd.Series) -> float:
    """
    Calcula el drawdown máximo de una serie de precios.
    
    Args:
        prices: Serie de precios
        
    Returns:
        Drawdown máximo (valor negativo)
    """
    if len(prices) < 2:
        return 0.0
    
    # Calcular retornos acumulados
    cumulative = (1 + prices.pct_change()).cumprod()
    
    # Calcular running maximum
    running_max = cumulative.expanding().max()
    
    # Calcular drawdown
    drawdown = (cumulative - running_max) / running_max
    
    return float(drawdown.min())


def calculate_var_cvar(returns: pd.Series, confidence_level: float = 0.95) -> tuple:
    """
    Calcula Value at Risk y Conditional Value at Risk.
    
    Args:
        returns: Serie de retornos
        confidence_level: Nivel de confianza (default: 0.95)
        
    Returns:
        Tupla (VaR, CVaR)
    """
    if len(returns) == 0:
        return 0.0, 0.0
    
    # Calcular el percentil para VaR
    var_percentile = (1 - confidence_level) * 100
    var = np.percentile(returns.dropna(), var_percentile)
    
    # Calcular CVaR (Expected Shortfall)
    cvar = returns[returns <= var].mean()
    
    return float(var), float(cvar)


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """
    Calcula el Sharpe Ratio anualizado.
    
    Args:
        returns: Serie de retornos
        risk_free_rate: Tasa libre de riesgo anual (default: 2%)
        
    Returns:
        Sharpe Ratio anualizado
    """
    if len(returns) < 2:
        return 0.0
    
    # Calcular retorno promedio y volatilidad
    mean_return = returns.mean()
    std_return = returns.std()
    
    if std_return == 0:
        return 0.0
    
    # Anualizar (asumiendo datos diarios)
    annual_return = mean_return * 252
    annual_std = std_return * np.sqrt(252)
    
    # Calcular Sharpe Ratio
    sharpe = (annual_return - risk_free_rate) / annual_std
    
    return float(sharpe)


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02, target_return: float = 0) -> float:
    """
    Calcula el Sortino Ratio (similar al Sharpe pero solo considera volatilidad negativa).
    
    Args:
        returns: Serie de retornos
        risk_free_rate: Tasa libre de riesgo anual
        target_return: Retorno objetivo
        
    Returns:
        Sortino Ratio anualizado
    """
    if len(returns) < 2:
        return 0.0
    
    # Filtrar solo retornos negativos
    downside_returns = returns[returns < target_return]
    
    if len(downside_returns) == 0:
        return 0.0
    
    # Calcular desviación downside
    downside_std = downside_returns.std()
    
    if downside_std == 0:
        return 0.0
    
    # Anualizar
    annual_return = returns.mean() * 252
    annual_downside_std = downside_std * np.sqrt(252)
    
    # Calcular Sortino Ratio
    sortino = (annual_return - risk_free_rate) / annual_downside_std
    
    return float(sortino)


def calculate_calmar_ratio(returns: pd.Series, prices: pd.Series = None) -> float:
    """
    Calcula el Calmar Ratio (retorno anualizado / max drawdown).
    
    Args:
        returns: Serie de retornos
        prices: Serie de precios (opcional, se calcula si no se proporciona)
        
    Returns:
        Calmar Ratio
    """
    if len(returns) < 2:
        return 0.0
    
    # Calcular retorno anualizado
    annual_return = returns.mean() * 252
    
    # Calcular max drawdown
    if prices is None:
        # Reconstruir precios desde retornos
        prices = (1 + returns).cumprod()
    
    max_dd = abs(calculate_max_drawdown(prices))
    
    if max_dd == 0:
        return 0.0
    
    return float(annual_return / max_dd)



@dataclass
class RiskMetrics:
    """Métricas de riesgo para una posición o portfolio"""
    var_95: float  # Value at Risk 95%
    var_99: float  # Value at Risk 99%
    cvar_95: float  # Conditional VaR 95%
    cvar_99: float  # Conditional VaR 99%
    expected_shortfall: float
    max_drawdown: float
    volatility: float
    beta: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    information_ratio: float
    tracking_error: float
    downside_deviation: float
    upside_potential: float
    omega_ratio: float
    tail_ratio: float
    
    def to_dict(self) -> Dict:
        return {
            'var_95': self.var_95,
            'var_99': self.var_99,
            'cvar_95': self.cvar_95,
            'cvar_99': self.cvar_99,
            'expected_shortfall': self.expected_shortfall,
            'max_drawdown': self.max_drawdown,
            'volatility': self.volatility,
            'beta': self.beta,
            'sharpe_ratio': self.sharpe_ratio,
            'sortino_ratio': self.sortino_ratio,
            'calmar_ratio': self.calmar_ratio,
            'information_ratio': self.information_ratio,
            'tracking_error': self.tracking_error,
            'downside_deviation': self.downside_deviation,
            'upside_potential': self.upside_potential,
            'omega_ratio': self.omega_ratio,
            'tail_ratio': self.tail_ratio
        }

@dataclass
class RiskLimits:
    """Límites de riesgo configurables"""
    max_position_size: float = 0.1  # 10% máximo por posición
    max_portfolio_var: float = 0.05  # VaR máximo 5%
    max_drawdown: float = 0.15  # Drawdown máximo 15%
    max_leverage: float = 2.0  # Apalancamiento máximo
    max_correlation_exposure: float = 0.8  # Exposición máxima a activos correlacionados
    max_sector_exposure: float = 0.3  # Exposición máxima por sector
    min_liquidity_ratio: float = 0.2  # Ratio mínimo de liquidez
    max_concentration_index: float = 0.3  # Índice Herfindahl máximo
    daily_loss_limit: float = 0.02  # Límite de pérdida diaria 2%
    weekly_loss_limit: float = 0.05  # Límite de pérdida semanal 5%
    monthly_loss_limit: float = 0.10  # Límite de pérdida mensual 10%

@dataclass
class Position:
    """Representa una posición en el portfolio"""
    symbol: str
    quantity: float
    entry_price: float
    current_price: float
    entry_time: datetime
    position_type: str  # 'long' o 'short'
    stop_loss: float
    take_profit: float
    
    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price
    
    @property
    def pnl(self) -> float:
        if self.position_type == 'long':
            return (self.current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - self.current_price) * self.quantity
    
    @property
    def pnl_percentage(self) -> float:
        return self.pnl / (self.entry_price * abs(self.quantity))

    # Funciones optimizadas con Numba
    @jit(nopython=True, parallel=True, cache=True)
    def calculate_portfolio_var_parallel(returns: np.ndarray, weights: np.ndarray, 
                                        confidence_level: float, n_simulations: int) -> float:
        """Calcula VaR del portfolio usando simulación Monte Carlo paralela"""
        n_assets = returns.shape[1]
        n_periods = returns.shape[0]
        
        # Calcular media y covarianza
        mean_returns = np.zeros(n_assets)
        for i in range(n_assets):
            mean_returns[i] = np.mean(returns[:, i])
        
        # Simulaciones paralelas
        portfolio_returns = np.zeros(n_simulations)
        
        for sim in prange(n_simulations):
            # Generar retorno aleatorio
            random_idx = np.random.randint(0, n_periods)
            sim_returns = returns[random_idx, :]
            
            # Calcular retorno del portfolio
            portfolio_returns[sim] = np.dot(weights, sim_returns)
        
        # Calcular VaR
        var_threshold = int((1 - confidence_level) * n_simulations)
        sorted_returns = np.sort(portfolio_returns)
        
        return sorted_returns[var_threshold]

    @jit(nopython=True, cache=True)
    def calculate_drawdown_series(equity_curve: np.ndarray) -> np.ndarray:
        """Calcula serie de drawdowns"""
        n = len(equity_curve)
        drawdowns = np.zeros(n)
        running_max = equity_curve[0]
        
        for i in range(n):
            if equity_curve[i] > running_max:
                running_max = equity_curve[i]
            
            if running_max > 0:
                drawdowns[i] = (equity_curve[i] - running_max) / running_max
        
        return drawdowns

class RiskCalculator:
    """Calculador de métricas de riesgo con paralelización"""
    
    def __init__(self):
        self.cache = data_cache
        self.executor = shared_process_pool
        logger.info(f"RiskCalculator inicializado y usando pool de workers compartido.")

    def calculate_risk_metrics(self, returns: pd.Series, 
                              benchmark_returns: pd.Series = None,
                              risk_free_rate: float = 0.02) -> RiskMetrics:
        """
        Calcula conjunto completo de métricas de riesgo
        
        Args:
            returns: Serie de retornos
            benchmark_returns: Retornos del benchmark (opcional)
            risk_free_rate: Tasa libre de riesgo anualizada
        
        Returns:
            RiskMetrics object
        """
        clean_returns = returns.dropna().values
        
        # VaR y CVaR
        var_95 = np.percentile(clean_returns, 5)
        var_99 = np.percentile(clean_returns, 1)
        cvar_95 = clean_returns[clean_returns <= var_95].mean()
        cvar_99 = clean_returns[clean_returns <= var_99].mean()
        
        # Expected Shortfall
        expected_shortfall = cvar_95
        
        # Volatilidad
        volatility = np.std(clean_returns) * np.sqrt(252)
        
        # Drawdown
        cumulative = (1 + pd.Series(clean_returns)).cumprod()
        drawdown_series = calculate_drawdown_series(cumulative.values)
        max_drawdown = np.min(drawdown_series)
        
        # Ratios
        excess_returns = clean_returns - risk_free_rate / 252
        sharpe_ratio = np.mean(excess_returns) / np.std(clean_returns) * np.sqrt(252) if np.std(clean_returns) > 0 else 0
        
        # Sortino Ratio
        downside_returns = clean_returns[clean_returns < 0]
        downside_deviation = np.std(downside_returns) * np.sqrt(252) if len(downside_returns) > 0 else 0.01
        sortino_ratio = np.mean(excess_returns) / downside_deviation * np.sqrt(252) if downside_deviation > 0 else 0
        
        # Calmar Ratio
        annual_return = np.mean(clean_returns) * 252
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Beta e Information Ratio
        if benchmark_returns is not None:
            clean_benchmark = benchmark_returns.dropna().values
            min_len = min(len(clean_returns), len(clean_benchmark))
            
            if min_len > 1:
                cov_matrix = np.cov(clean_returns[:min_len], clean_benchmark[:min_len])
                beta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] != 0 else 1
                
                tracking_error = np.std(clean_returns[:min_len] - clean_benchmark[:min_len]) * np.sqrt(252)
                active_return = (np.mean(clean_returns[:min_len]) - np.mean(clean_benchmark[:min_len])) * 252
                information_ratio = active_return / tracking_error if tracking_error > 0 else 0
            else:
                beta = 1
                tracking_error = 0
                information_ratio = 0
        else:
            beta = 1
            tracking_error = 0
            information_ratio = 0
        
        # Omega Ratio
        threshold = 0
        gains = clean_returns[clean_returns > threshold] - threshold
        losses = threshold - clean_returns[clean_returns <= threshold]
        omega_ratio = gains.sum() / losses.sum() if losses.sum() > 0 else 1
        
        # Tail Ratio
        right_tail = np.percentile(clean_returns, 95)
        left_tail = np.percentile(clean_returns, 5)
        tail_ratio = abs(right_tail / left_tail) if left_tail != 0 else 1
        
        # Upside Potential
        upside_returns = clean_returns[clean_returns > 0]
        upside_potential = np.mean(upside_returns) * len(upside_returns) / len(clean_returns) if len(upside_returns) > 0 else 0
        
        return RiskMetrics(
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            cvar_99=cvar_99,
            expected_shortfall=expected_shortfall,
            max_drawdown=max_drawdown,
            volatility=volatility,
            beta=beta,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            information_ratio=information_ratio,
            tracking_error=tracking_error,
            downside_deviation=downside_deviation,
            upside_potential=upside_potential,
            omega_ratio=omega_ratio,
            tail_ratio=tail_ratio
        )
    
    def calculate_portfolio_risk(self, positions: List[Position],
                                price_history: Dict[str, pd.DataFrame],
                                correlations: pd.DataFrame = None) -> Optional[RiskMetrics]: # <-- FIX: Añadir Optional
        """
        Calcula métricas de riesgo para un portfolio completo
        """
        if not positions:
            return None
        
        total_value = sum(abs(pos.market_value) for pos in positions)
        if total_value == 0:
            return None

        weights = {pos.symbol: pos.market_value / total_value for pos in positions}
        
        returns_dict = {}
        for symbol in weights.keys():
            if symbol in price_history:
                df = price_history[symbol]
                
                # <-- FIX: Asegurarse de que el DataFrame no sea None
                if df is not None:
                    if 'log_returns' in df.columns:
                        returns_dict[symbol] = df['log_returns']
                    elif 'close' in df.columns:
                        returns_dict[symbol] = df['close'].pct_change()

        if not returns_dict:
            return None
        
        returns_df = pd.DataFrame(returns_dict).dropna()
        
        if returns_df.empty:
            return None

        portfolio_returns = pd.Series(0.0, index=returns_df.index)
        for symbol, weight in weights.items():
            if symbol in returns_df.columns:
                portfolio_returns += returns_df[symbol] * weight
        
        return self.calculate_risk_metrics(portfolio_returns)


class PortfolioOptimizer:
    """Optimizador de portfolio con múltiples métodos"""
    
    def __init__(self):
        self.cache = data_cache
        logger.info("PortfolioOptimizer inicializado")
    
    def optimize_markowitz(self, expected_returns: pd.Series,
                          cov_matrix: pd.DataFrame,
                          risk_free_rate: float = 0.02,
                          target_return: float = None,
                          target_volatility: float = None) -> Dict[str, float]:
        """
        Optimización de Markowitz (Mean-Variance)
        
        Args:
            expected_returns: Retornos esperados por activo
            cov_matrix: Matriz de covarianza
            risk_free_rate: Tasa libre de riesgo
            target_return: Retorno objetivo (opcional)
            target_volatility: Volatilidad objetivo (opcional)
        
        Returns:
            Diccionario con pesos óptimos
        """
        ef = EfficientFrontier(expected_returns, cov_matrix)
        
        if target_return:
            weights = ef.efficient_return(target_return)
        elif target_volatility:
            weights = ef.efficient_risk(target_volatility)
        else:
            # Maximizar Sharpe Ratio
            weights = ef.max_sharpe(risk_free_rate)
        
        cleaned_weights = ef.clean_weights()
        
        return cleaned_weights
    
    def optimize_risk_parity(self, cov_matrix: pd.DataFrame) -> Dict[str, float]:
        """
        Optimización Risk Parity (Equal Risk Contribution)
        
        Args:
            cov_matrix: Matriz de covarianza
        
        Returns:
            Diccionario con pesos óptimos
        """
        n_assets = len(cov_matrix)
        
        # Función objetivo: minimizar diferencia en contribución al riesgo
        def risk_parity_objective(weights):
            portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
            marginal_contrib = cov_matrix @ weights
            contrib = weights * marginal_contrib / portfolio_vol
            
            # Penalizar desviación de contribución igual
            target_contrib = portfolio_vol / n_assets
            return np.sum((contrib - target_contrib) ** 2)
        
        # Restricciones
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Suma = 1
        ]
        
        # Bounds (0 <= w <= 1)
        bounds = [(0, 1) for _ in range(n_assets)]
        
        # Optimizar
        initial_weights = np.ones(n_assets) / n_assets
        result = minimize(
            risk_parity_objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        if result.success:
            return dict(zip(cov_matrix.columns, result.x))
        else:
            logger.warning("Optimización Risk Parity no convergió")
            return dict(zip(cov_matrix.columns, initial_weights))
    
    def optimize_hierarchical_risk_parity(self, returns_df: pd.DataFrame) -> Dict[str, float]:
        """
        Hierarchical Risk Parity (HRP) - Método de López de Prado
        
        Args:
            returns_df: DataFrame con retornos históricos
        
        Returns:
            Diccionario con pesos óptimos
        """
        hrp = HRPOpt(returns_df)
        weights = hrp.optimize()
        
        return weights
    
    def optimize_black_litterman(self, market_caps: Dict[str, float],
                                cov_matrix: pd.DataFrame,
                                views: pd.DataFrame,
                                view_confidences: List[float],
                                risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Optimización Black-Litterman con views del mercado
        
        Args:
            market_caps: Capitalización de mercado por activo
            cov_matrix: Matriz de covarianza
            views: DataFrame con views (predicciones)
            view_confidences: Confianza en cada view
            risk_free_rate: Tasa libre de riesgo
        
        Returns:
            Diccionario con pesos óptimos
        """
        # Calcular pesos de mercado
        total_cap = sum(market_caps.values())
        market_weights = {k: v/total_cap for k, v in market_caps.items()}
        
        # Prior (equilibrio de mercado)
        delta = 2.5  # Aversión al riesgo del mercado
        prior_returns = delta * cov_matrix @ pd.Series(market_weights)
        
        # Incorporar views usando Black-Litterman
        tau = 0.05  # Incertidumbre en el prior
        
        # Matriz P (picking matrix)
        P = views.values
        
        # Vector Q (views sobre retornos)
        Q = views.sum(axis=1).values
        
        # Matriz Omega (incertidumbre de las views)
        omega = np.diag([1/c for c in view_confidences]) * tau
        
        # Posterior
        posterior_cov = np.linalg.inv(
            np.linalg.inv(tau * cov_matrix) + P.T @ np.linalg.inv(omega) @ P
        )
        
        posterior_returns = posterior_cov @ (
            np.linalg.inv(tau * cov_matrix) @ prior_returns + 
            P.T @ np.linalg.inv(omega) @ Q
        )
        
        # Optimizar con posterior
        ef = EfficientFrontier(posterior_returns, cov_matrix + posterior_cov)
        weights = ef.max_sharpe(risk_free_rate)
        
        return ef.clean_weights()
    
    def optimize_cvar(self, returns_df: pd.DataFrame,
                     confidence_level: float = 0.95,
                     target_return: float = None) -> Dict[str, float]:
        """
        Optimización minimizando CVaR (Conditional Value at Risk)
        
        Args:
            returns_df: DataFrame con retornos históricos
            confidence_level: Nivel de confianza para CVaR
            target_return: Retorno mínimo requerido
        
        Returns:
            Diccionario con pesos óptimos
        """
        n_assets = len(returns_df.columns)
        n_scenarios = len(returns_df)
        
        # Variables de decisión
        weights = cp.Variable(n_assets)
        alpha = cp.Variable()  # VaR
        z = cp.Variable(n_scenarios)  # Variables auxiliares
        
        # Retornos del portfolio en cada escenario
        portfolio_returns = returns_df.values @ weights
        
        # Restricciones
        constraints = [
            weights >= 0,  # No short selling
            cp.sum(weights) == 1,  # Fully invested
            z >= 0,
            z >= alpha - portfolio_returns  # Para calcular CVaR
        ]
        
        # Agregar restricción de retorno mínimo si se especifica
        if target_return:
            mean_return = returns_df.mean().values @ weights
            constraints.append(mean_return >= target_return)
        
        # Función objetivo: minimizar CVaR
        cvar = alpha - (1 / (n_scenarios * (1 - confidence_level))) * cp.sum(z)
        
        # Problema de optimización
        problem = cp.Problem(cp.Minimize(cvar), constraints)
        problem.solve(solver=cp.ECOS)
        
        if problem.status == 'optimal':
            return dict(zip(returns_df.columns, weights.value))
        else:
            logger.warning(f"Optimización CVaR no convergió: {problem.status}")
            # Retornar pesos iguales como fallback
            equal_weights = np.ones(n_assets) / n_assets
            return dict(zip(returns_df.columns, equal_weights))

class StressTestEngine:
    """Motor de stress testing y análisis de escenarios"""
    
    def __init__(self):
        self.scenarios = self._load_historical_scenarios()
        self.executor = shared_process_pool
        logger.info(f"StressTestEngine inicializado y usando pool de workers compartido.")
    
    def _load_historical_scenarios(self) -> Dict[str, Dict]:
        """Carga escenarios históricos de crisis"""
        return {
            'black_monday_1987': {
                'name': 'Black Monday 1987',
                'equity_shock': -0.22,
                'volatility_multiplier': 5,
                'correlation_increase': 0.3
            },
            'asian_crisis_1997': {
                'name': 'Asian Financial Crisis 1997',
                'equity_shock': -0.35,
                'volatility_multiplier': 3,
                'correlation_increase': 0.4
            },
            'dotcom_crash_2000': {
                'name': 'Dot-com Crash 2000',
                'equity_shock': -0.40,
                'volatility_multiplier': 3.5,
                'correlation_increase': 0.3
            },
            'financial_crisis_2008': {
                'name': 'Financial Crisis 2008',
                'equity_shock': -0.50,
                'volatility_multiplier': 6,
                'correlation_increase': 0.5
            },
            'covid_crash_2020': {
                'name': 'COVID-19 Crash 2020',
                'equity_shock': -0.35,
                'volatility_multiplier': 8,
                'correlation_increase': 0.6
            }
        }
    

    def run_stress_test(self, positions: List[Position],
                       price_history: Dict[str, pd.DataFrame],
                       scenario_name: str = None) -> Dict[str, Any]:
        results = {}
        
        if scenario_name:
            scenarios = {scenario_name: self.scenarios[scenario_name]}
        else:
            scenarios = self.scenarios
        
        futures = {}
        for name, scenario in scenarios.items():
            # Usar la función estática
            future = self.executor.submit(
                _run_single_scenario_static,
                positions, price_history, scenario
            )
            futures[future] = name
        
        # Recolectar resultados
        for future in as_completed(futures):
            scenario_name = futures[future]
            try:
                results[scenario_name] = future.result()
            except Exception as e:
                logger.error(f"Error en stress test {scenario_name}: {e}")
                results[scenario_name] = {'error': str(e)}

        # --- FIX ENDS HERE ---
                
        # Calcular peor escenario
        worst_loss = float('inf')
        worst_scenario = None
        
        for name, result in results.items():
            if 'portfolio_loss' in result and isinstance(result['portfolio_loss'], (int, float)):
                if result['portfolio_loss'] < worst_loss:
                    worst_loss = result['portfolio_loss']
                    worst_scenario = name
        
        results['worst_case'] = {
            'scenario': worst_scenario,
            'loss': worst_loss if worst_loss != float('inf') else 0
        }
        
        return results
    
    
    
    def monte_carlo_stress_test(self, positions: List[Position],
                               price_history: Dict[str, pd.DataFrame],
                               n_simulations: int = 10000,
                               horizon_days: int = 10) -> Dict[str, Any]:
        """
        Stress test usando simulación Monte Carlo
        
        Args:
            positions: Lista de posiciones
            price_history: Histórico de precios
            n_simulations: Número de simulaciones
            horizon_days: Horizonte temporal en días
        
        Returns:
            Resultados de la simulación
        """
        # Preparar datos
        returns_dict = {}
        for pos in positions:
            if pos.symbol in price_history:
                df = price_history[pos.symbol]
                if df is not None and 'log_returns' in df.columns:
                    returns_dict[pos.symbol] = df['log_returns'].dropna().values
        
        if not returns_dict:
            return {}
        
        # Calcular matriz de covarianza
        min_len = min(len(v) for v in returns_dict.values())
        returns_matrix = np.array([v[-min_len:] for v in returns_dict.values()]).T
        cov_matrix = np.cov(returns_matrix.T)
        mean_returns = np.mean(returns_matrix, axis=0)
        
        # Pesos del portfolio
        total_value = sum(abs(pos.market_value) for pos in positions)
        weights = np.array([pos.market_value / total_value for pos in positions])
        
        # Simulación Monte Carlo paralela
        portfolio_returns = np.zeros(n_simulations)
        
        # Usar función compilada con Numba
        portfolio_returns = self._run_monte_carlo_parallel(
            mean_returns, cov_matrix, weights, 
            n_simulations, horizon_days
        )
        
        # Calcular métricas de la distribución
        var_95 = np.percentile(portfolio_returns, 5)
        var_99 = np.percentile(portfolio_returns, 1)
        cvar_95 = np.mean(portfolio_returns[portfolio_returns <= var_95])
        expected_return = np.mean(portfolio_returns)
        volatility = np.std(portfolio_returns)
        
        # Probabilidad de pérdida
        prob_loss = np.mean(portfolio_returns < 0)
        
        # Pérdida máxima esperada
        worst_outcomes = np.sort(portfolio_returns)[:int(n_simulations * 0.01)]
        expected_max_loss = np.mean(worst_outcomes)
        
        return {
            'n_simulations': n_simulations,
            'horizon_days': horizon_days,
            'var_95': var_95,
            'var_99': var_99,
            'cvar_95': cvar_95,
            'expected_return': expected_return,
            'volatility': volatility,
            'prob_loss': prob_loss,
            'expected_max_loss': expected_max_loss,
            'distribution': {
                'min': np.min(portfolio_returns),
                'q1': np.percentile(portfolio_returns, 25),
                'median': np.median(portfolio_returns),
                'q3': np.percentile(portfolio_returns, 75),
                'max': np.max(portfolio_returns),
                'skewness': skew(portfolio_returns),
                'kurtosis': kurtosis(portfolio_returns)
            }
        }
    
    @staticmethod
    @jit(nopython=True, parallel=True)
    def _run_monte_carlo_parallel(mean_returns: np.ndarray,
                                 cov_matrix: np.ndarray,
                                 weights: np.ndarray,
                                 n_simulations: int,
                                 horizon_days: int) -> np.ndarray:
        """Ejecuta simulación Monte Carlo en paralelo con Numba"""
        n_assets = len(mean_returns)
        portfolio_returns = np.zeros(n_simulations)
        
        # Descomposición de Cholesky para generar correlaciones
        cholesky = np.linalg.cholesky(cov_matrix)
        
        for sim in prange(n_simulations):
            # Generar retornos aleatorios correlacionados
            random_returns = np.zeros((horizon_days, n_assets))
            
            for day in range(horizon_days):
                z = np.random.randn(n_assets)
                correlated_randoms = cholesky @ z
                random_returns[day] = mean_returns + correlated_randoms
            
            # Calcular retorno acumulado del portfolio
            portfolio_path = np.ones(horizon_days + 1)
            for day in range(horizon_days):
                daily_return = np.dot(weights, random_returns[day])
                portfolio_path[day + 1] = portfolio_path[day] * (1 + daily_return)
            
            portfolio_returns[sim] = portfolio_path[-1] - 1
        
        return portfolio_returns


class RiskManager:
    """Gestor principal de riesgo que orquesta todos los componentes"""
    
    def __init__(self, risk_limits: RiskLimits = None):
        self.risk_limits = risk_limits or RiskLimits()
        self.calculator = RiskCalculator()
        self.optimizer = PortfolioOptimizer()
        self.stress_tester = StressTestEngine()
        self.cache = data_cache
        
        # Historial de métricas
        self.risk_history = []
        self.breach_history = []
        
        # Modelo ML para detección de anomalías
        self.anomaly_detector = IsolationForest(
            contamination=0.05,
            random_state=42
        )
        
        logger.info("RiskManager inicializado con todos los módulos")
    
    def validate_signal(self, signal: TradingSignal,
                       current_positions: List[Position],
                       price_history: Dict[str, pd.DataFrame],
                       portfolio_value: float) -> Tuple[bool, str]:
        """
        Valida una señal de trading contra todos los límites de riesgo
        
        Args:
            signal: Señal a validar
            current_positions: Posiciones actuales
            price_history: Histórico de precios
            portfolio_value: Valor total del portfolio
        
        Returns:
            (aprobado, razón del rechazo)
        """
        # 1. Verificar tamaño de posición
        if signal.position_size > self.risk_limits.max_position_size * portfolio_value:
            return False, f"Posición muy grande: {signal.position_size/portfolio_value:.1%} > {self.risk_limits.max_position_size:.1%}"
        
        # 2. Verificar concentración
        symbol_exposure = sum(pos.market_value for pos in current_positions if pos.symbol == signal.symbol)
        new_exposure = symbol_exposure + signal.position_size
        
        if new_exposure > self.risk_limits.max_position_size * portfolio_value * 1.5:
            return False, f"Concentración excesiva en {signal.symbol}"
        
        # 3. Verificar VaR del portfolio
        temp_positions = current_positions.copy()
        temp_positions.append(Position(
            symbol=signal.symbol,
            quantity=signal.position_size / price_history[signal.symbol]['close'].iloc[-1],
            entry_price=price_history[signal.symbol]['close'].iloc[-1],
            current_price=price_history[signal.symbol]['close'].iloc[-1],
            entry_time=datetime.now(),
            position_type='long' if signal.signal_type.value > 0 else 'short',
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit
        ))
        
        portfolio_metrics = self.calculator.calculate_portfolio_risk(
            temp_positions, price_history
        )
        
        if portfolio_metrics and abs(portfolio_metrics.var_95) > self.risk_limits.max_portfolio_var:
            return False, f"VaR excesivo: {abs(portfolio_metrics.var_95):.2%} > {self.risk_limits.max_portfolio_var:.2%}"
        
        # 4. Verificar correlación
        if len(current_positions) > 0:
            correlations = self._calculate_position_correlations(
                signal.symbol, current_positions, price_history
            )
            
            high_corr_exposure = sum(
                pos.market_value for pos in current_positions 
                if correlations.get(pos.symbol, 0) > 0.7
            )
            
            if high_corr_exposure / portfolio_value > self.risk_limits.max_correlation_exposure:
                return False, f"Exposición alta a activos correlacionados"
        
        # 5. Verificar límites de pérdida diaria
        daily_pnl = self._calculate_daily_pnl(current_positions)
        if daily_pnl < -self.risk_limits.daily_loss_limit * portfolio_value:
            return False, f"Límite de pérdida diaria alcanzado"
        
        # 6. Verificar apalancamiento
        total_exposure = sum(abs(pos.market_value) for pos in temp_positions)
        leverage = total_exposure / portfolio_value
        
        if leverage > self.risk_limits.max_leverage:
            return False, f"Apalancamiento excesivo: {leverage:.1f}x > {self.risk_limits.max_leverage:.1f}x"
        
        # 7. Detección de anomalías
        if self._detect_risk_anomaly(signal, portfolio_metrics):
            return False, "Anomalía de riesgo detectada"
        
        return True, "Aprobado"
    
    def _calculate_position_correlations(self, new_symbol: str,
                                        positions: List[Position],
                                        price_history: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """Calcula correlaciones entre el nuevo símbolo y posiciones existentes"""
        correlations = {}
        
        if new_symbol not in price_history:
            return correlations
        
        new_returns = price_history[new_symbol].get('log_returns', pd.Series())
        
        for pos in positions:
            if pos.symbol in price_history:
                pos_returns = price_history[pos.symbol].get('log_returns', pd.Series())
                
                # Alinear series
                aligned = pd.concat([new_returns, pos_returns], axis=1).dropna()
                if len(aligned) > 20:
                    corr = aligned.corr().iloc[0, 1]
                    correlations[pos.symbol] = corr
        
        return correlations
    
    def _calculate_daily_pnl(self, positions: List[Position]) -> float:
        """Calcula el P&L del día actual"""
        daily_pnl = 0
        
        for pos in positions:
            # Estimar P&L diario (simplificado)
            if hasattr(pos, 'entry_time'):
                if (datetime.now() - pos.entry_time).days == 0:
                    daily_pnl += pos.pnl
        
        return daily_pnl
    
    def _detect_risk_anomaly(self, signal: TradingSignal,
                            metrics: RiskMetrics) -> bool:
        """Detecta anomalías de riesgo usando ML"""
        if metrics is None:
            return False
        
        # Preparar features
        features = [
            signal.confidence,
            signal.predicted_return,
            signal.risk_level.value,
            metrics.var_95,
            metrics.volatility,
            metrics.sharpe_ratio,
            metrics.max_drawdown
        ]
        
        # Detectar anomalía
        try:
            anomaly_score = self.anomaly_detector.decision_function([features])[0]
            return anomaly_score < -0.1  # Umbral para anomalía
        except:
            return False
    
    def rebalance_portfolio(self, current_positions: List[Position],
                          price_history: Dict[str, pd.DataFrame],
                          optimization_method: str = 'markowitz',
                          target_return: float = None) -> Dict[str, float]:
        """
        Rebalancea el portfolio usando optimización
        
        Args:
            current_positions: Posiciones actuales
            price_history: Histórico de precios
            optimization_method: Método de optimización
            target_return: Retorno objetivo
        
        Returns:
            Nuevos pesos objetivo
        """
        # Preparar datos
        symbols = list(set(pos.symbol for pos in current_positions))
        
        returns_dict = {}
        for symbol in symbols:
            if symbol in price_history:
                df = price_history[symbol]
                if df is not None and 'log_returns' in df.columns:
                    returns_dict[symbol] = df['log_returns']
        
        if not returns_dict:
            return {}
        
        returns_df = pd.DataFrame(returns_dict).dropna()
        
        # Calcular inputs para optimización
        expected_returns = returns_df.mean() * 252
        cov_matrix = returns_df.cov() * 252
        
        # Optimizar según método seleccionado
        if optimization_method == 'markowitz':
            weights = self.optimizer.optimize_markowitz(
                expected_returns, cov_matrix, target_return=target_return
            )
        elif optimization_method == 'risk_parity':
            weights = self.optimizer.optimize_risk_parity(cov_matrix)
        elif optimization_method == 'hrp':
            weights = self.optimizer.optimize_hierarchical_risk_parity(returns_df)
        elif optimization_method == 'cvar':
            weights = self.optimizer.optimize_cvar(returns_df, target_return=target_return)
        else:
            # Por defecto, pesos iguales
            weights = {s: 1/len(symbols) for s in symbols}
        
        return weights
    
    def generate_risk_report(self, positions: List[Position],
                           price_history: Dict[str, pd.DataFrame],
                           portfolio_value: float) -> Dict[str, Any]:
        """
        Genera reporte completo de riesgo.
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'portfolio_value': portfolio_value,
            'positions_count': len(positions),
            'risk_metrics': {},
            'stress_test': {},
            'risk_limits': {},
            'recommendations': []
        }
        
        # CORRECCIÓN: Inicializar portfolio_metrics como None
        portfolio_metrics = None
        
        if positions:
            # Filtrar el historial de precios para asegurar que no haya Nones
            valid_price_history = {k: v for k, v in price_history.items() if v is not None}
            
            portfolio_metrics = self.calculator.calculate_portfolio_risk(
                positions, valid_price_history
            )
            
            # El resto de la lógica solo se ejecuta si el cálculo de métricas fue exitoso
            if portfolio_metrics:
                report['risk_metrics'] = portfolio_metrics.to_dict()
                
                stress_results = self.stress_tester.run_stress_test(
                    positions, valid_price_history
                )
                report['stress_test'] = stress_results
                
                mc_results = self.stress_tester.monte_carlo_stress_test(
                    positions, valid_price_history, n_simulations=5000
                )
                report['monte_carlo'] = mc_results
        
        # Verificar límites de riesgo
        report['risk_limits'] = {
            'max_position_size': {
                'limit': self.risk_limits.max_position_size,
                'current': max((pos.market_value/portfolio_value for pos in positions), default=0),
                'breached': False
            },
            'max_portfolio_var': {
                'limit': self.risk_limits.max_portfolio_var,
                'current': abs(report['risk_metrics'].get('var_95', 0)),
                'breached': False
            },
            'max_drawdown': {
                'limit': self.risk_limits.max_drawdown,
                'current': abs(report['risk_metrics'].get('max_drawdown', 0)),
                'breached': False
            }
        }
        
        # Verificar brechas
        for metric, data in report['risk_limits'].items():
            if data['current'] > data['limit']:
                data['breached'] = True
                report['recommendations'].append(
                    f"ALERTA: {metric} excede el límite ({data['current']:.2%} > {data['limit']:.2%})"
                )
        
        # Recomendaciones adicionales
        if portfolio_metrics:
            if portfolio_metrics.sharpe_ratio < 0.5:
                report['recommendations'].append(
                    "Sharpe Ratio bajo. Considerar rebalanceo del portfolio"
                )
            
            if portfolio_metrics.tail_ratio < 0.8:
                report['recommendations'].append(
                    "Tail ratio desfavorable. Riesgo de cola alto"
                )
        
        # Guardar en historial
        self.risk_history.append(report)
        
        # Mantener solo últimos 100 reportes
        if len(self.risk_history) > 100:
            self.risk_history = self.risk_history[-100:]
        
        return report



# Instancia singleton global
risk_manager = RiskManager()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE GESTIÓN DE RIESGO ===")
    
    # Crear posiciones de prueba
    test_positions = [
        Position(
            symbol='AAPL',
            quantity=100,
            entry_price=150,
            current_price=155,
            entry_time=datetime.now(),
            position_type='long',
            stop_loss=145,
            take_profit=165
        ),
        Position(
            symbol='MSFT',
            quantity=50,
            entry_price=300,
            current_price=295,
            entry_time=datetime.now(),
            position_type='long',
            stop_loss=290,
            take_profit=320
        )
    ]
    
    print(f"\n📊 Posiciones de prueba: {len(test_positions)}")
    
    # Calcular métricas de riesgo
    calculator = RiskCalculator()
    
    # Generar retornos de prueba
    test_returns = pd.Series(np.random.randn(252) * 0.02)
    metrics = calculator.calculate_risk_metrics(test_returns)
    
    print("\n📈 Métricas de Riesgo:")
    print(f"  VaR 95%: {metrics.var_95:.2%}")
    print(f"  CVaR 95%: {metrics.cvar_95:.2%}")
    print(f"  Volatilidad: {metrics.volatility:.2%}")
    print(f"  Sharpe Ratio: {metrics.sharpe_ratio:.2f}")
    print(f"  Max Drawdown: {metrics.max_drawdown:.2%}")
    
    # Test de stress
    print("\n🔥 Ejecutando Stress Tests...")
    stress_tester = StressTestEngine()
    
    # Datos de prueba
    test_price_history = {}
    for symbol in ['AAPL', 'MSFT']:
        dates = pd.date_range('2023-01-01', periods=252, freq='D')
        prices = 100 * np.exp(np.cumsum(np.random.randn(252) * 0.02))
        test_price_history[symbol] = pd.DataFrame({
            'close': prices,
            'log_returns': np.log(prices / prices.shift(1))
        }, index=dates)
    
    stress_results = stress_tester.run_stress_test(
        test_positions,
        test_price_history,
        'financial_crisis_2008'
    )
    
    print(f"\n  Escenario: Crisis Financiera 2008")
    if 'financial_crisis_2008' in stress_results:
        result = stress_results['financial_crisis_2008']
        print(f"  Pérdida del portfolio: {result['portfolio_loss_pct']:.2%}")
        print(f"  VaR estresado: {result['stressed_var']:.2%}")
    
    print("\n✅ Test completado exitosamente")





def _run_single_scenario_static(positions: List[Position],
                                price_history: Dict[str, pd.DataFrame],
                                scenario: Dict) -> Dict[str, float]:
    """Ejecuta un escenario individual de stress (función estática para paralelismo)"""
    initial_value = sum(pos.market_value for pos in positions)
    shocked_value = 0
    position_impacts = {}
    
    for position in positions:
        if position.symbol in price_history and price_history[position.symbol] is not None:
            base_shock = scenario['equity_shock']
            df = price_history[position.symbol]
            beta = df['beta'].iloc[-1] if 'beta' in df.columns else 1.0
            price_shock = base_shock * beta
            shocked_price = position.current_price * (1 + price_shock)

            if position.position_type == 'long':
                shocked_position_value = position.quantity * shocked_price
            else:
                shocked_position_value = position.quantity * (2 * position.entry_price - shocked_price)
            
            position_impacts[position.symbol] = {
                'initial_value': position.market_value,
                'shocked_value': shocked_position_value,
                'loss': shocked_position_value - position.market_value
            }
            shocked_value += shocked_position_value

    portfolio_loss = shocked_value - initial_value
    portfolio_loss_pct = portfolio_loss / initial_value if initial_value > 0 else 0
    stressed_var = portfolio_loss_pct * scenario['volatility_multiplier']
    
    return {
        'scenario_name': scenario['name'],
        'portfolio_loss': portfolio_loss,
        'portfolio_loss_pct': portfolio_loss_pct,
        'stressed_var': stressed_var
    }
# src/strategies/advanced_strategies.py
"""
Implementaciones específicas de estrategias de trading avanzadas
Incluye Mean Reversion, Momentum, Pairs Trading, Network-based, y más
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from scipy import stats
from statsmodels.tsa.stattools import coint
import warnings

# Importar la estrategia base
from src.strategies.base import (
    BaseStrategy, TradingSignal, SignalType, RiskLevel,
    LSTMModel, TransformerModel, DEVICE
)

# Importar módulos de análisis
from src.core.config_manager import config_manager, data_cache
from src.data.processor import data_processor
from src.data.fetcher import data_fetcher
from src.analysis.statistical import statistical_analysis
from src.analysis.network import network_analysis
from src.analysis.econophysics import econophysics_analysis

# Machine Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
import lightgbm as lgb

# Configuración
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

NUM_CORES = mp.cpu_count()
MAX_WORKERS = max(1, NUM_CORES - 1)

class MeanReversionStrategy(BaseStrategy):
    """Estrategia de reversión a la media con ML"""
    
    def __init__(self, symbols: List[str], 
                 zscore_threshold: float = 2.0,
                 lookback_window: int = 20,
                 **kwargs):
        super().__init__("MeanReversion", symbols, **kwargs)
        self.zscore_threshold = zscore_threshold
        self.lookback_window = lookback_window
        self.cointegration_pairs = []
    
    def train_models(self, training_data: Dict[str, pd.DataFrame]):
        """Entrena modelos para detectar oportunidades de mean reversion"""
        
        # 1. Encontrar pares cointegrados
        logger.info("Buscando pares cointegrados...")
        prices_dict = {}
        for symbol, df in training_data.items():
            if 'adjusted_close' in df.columns:
                prices_dict[symbol] = df['adjusted_close']
        
        # Usar análisis estadístico para encontrar pares
        coint_results = statistical_analysis.cointegration.find_cointegrated_pairs(
            prices_dict, 
            significance=0.05
        )
        
        self.cointegration_pairs = coint_results[:10]  # Top 10 pares
        logger.info(f"Encontrados {len(self.cointegration_pairs)} pares cointegrados")
        
        # 2. Entrenar modelo de detección de anomalías para cada símbolo
        for symbol in self.symbols:
            if symbol not in training_data:
                continue
            
            df = training_data[symbol]
            features = self._prepare_mean_reversion_features(df)
            
            if features.empty:
                continue
            
            # Isolation Forest para detectar puntos de reversión
            iso_forest = IsolationForest(
                contamination=0.1,
                random_state=42,
                n_jobs=-1
            )
            
            iso_forest.fit(features.values)
            self.models[symbol] = {'anomaly_detector': iso_forest}
            
            # Entrenar predictor de magnitud de reversión
            X = features.values
            y = df['log_returns'].shift(-self.lookback_window).rolling(self.lookback_window).sum()
            
            # Eliminar NaN
            mask = ~np.isnan(y)
            X_clean = X[mask]
            y_clean = y[mask].values
            
            if len(X_clean) > 100:
                # LightGBM para predecir magnitud
                lgb_model = lgb.LGBMRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.05,
                    n_jobs=-1
                )
                
                lgb_model.fit(X_clean, y_clean)
                self.models[symbol]['magnitude_predictor'] = lgb_model
            
            logger.info(f"✓ Modelo de mean reversion entrenado para {symbol}")
    
    def _prepare_mean_reversion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepara features específicos para mean reversion"""
        features = pd.DataFrame(index=df.index)
        
        # Z-scores de diferentes ventanas
        for window in [10, 20, 50]:
            if len(df) > window:
                mean = df['close'].rolling(window).mean()
                std = df['close'].rolling(window).std()
                features[f'zscore_{window}'] = (df['close'] - mean) / std
        
        # Distancia desde máximos/mínimos
        for window in [20, 50]:
            if len(df) > window:
                features[f'dist_from_high_{window}'] = (
                    df['close'] / df['close'].rolling(window).max() - 1
                )
                features[f'dist_from_low_{window}'] = (
                    df['close'] / df['close'].rolling(window).min() - 1
                )
        
        # Bollinger Bands position
        if 'BBL_20_2.0' in df.columns and 'BBU_20_2.0' in df.columns:
            bb_width = df['BBU_20_2.0'] - df['BBL_20_2.0']
            features['bb_position'] = (df['close'] - df['BBL_20_2.0']) / bb_width
        
        # RSI extremos
        if 'RSI_14' in df.columns:
            features['rsi_oversold'] = (30 - df['RSI_14']).clip(lower=0)
            features['rsi_overbought'] = (df['RSI_14'] - 70).clip(lower=0)
        
        # Velocidad del movimiento
        features['momentum_5d'] = df['close'].pct_change(5)
        features['momentum_20d'] = df['close'].pct_change(20)
        
        # Volatilidad
        if 'realized_vol_20' in df.columns:
            features['volatility'] = df['realized_vol_20']
            features['vol_percentile'] = df['realized_vol_20'].rolling(252).rank(pct=True)
        
        return features.fillna(0)
    
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """Genera señales de mean reversion"""
        signals = []
        
        # Señales para símbolos individuales
        for symbol in self.symbols:
            if symbol not in data or symbol not in self.models:
                continue
            
            df = data[symbol]
            features = self._prepare_mean_reversion_features(df)
            
            if features.empty:
                continue
            
            # Última observación
            X = features.iloc[-1:].values
            
            # Detectar anomalía
            anomaly_score = self.models[symbol]['anomaly_detector'].decision_function(X)[0]
            is_anomaly = anomaly_score < -0.1
            
            # Z-score actual
            current_zscore = features[f'zscore_{self.lookback_window}'].iloc[-1]
            
            # Generar señal si hay reversión potencial
            if abs(current_zscore) > self.zscore_threshold or is_anomaly:
                # Predecir magnitud si tenemos el modelo
                if 'magnitude_predictor' in self.models[symbol]:
                    predicted_return = self.models[symbol]['magnitude_predictor'].predict(X)[0]
                else:
                    predicted_return = -current_zscore * 0.01  # Estimación simple
                
                # Tipo de señal (contrarian)
                if current_zscore > self.zscore_threshold:
                    signal_type = SignalType.SHORT  # Precio muy alto, esperamos caída
                elif current_zscore < -self.zscore_threshold:
                    signal_type = SignalType.LONG  # Precio muy bajo, esperamos subida
                else:
                    continue
                
                # Calcular confianza
                confidence = min(abs(current_zscore) / 3, 1.0) * 0.7
                if is_anomaly:
                    confidence += 0.3
                confidence = min(confidence, 1.0)
                
                # Nivel de riesgo
                current_vol = df['realized_vol_20'].iloc[-1] if 'realized_vol_20' in df.columns else 0.02
                risk_level = RiskLevel.HIGH if current_vol > 0.2 else RiskLevel.MEDIUM
                
                # Stop loss y take profit
                atr = df['ATR_14'].iloc[-1] if 'ATR_14' in df.columns else df['close'].rolling(14).std().iloc[-1]
                
                if signal_type == SignalType.LONG:
                    stop_loss = -atr * 1.5  # Stop más ajustado para mean reversion
                    take_profit = atr * 2
                else:
                    stop_loss = atr * 1.5
                    take_profit = -atr * 2
                
                signal = TradingSignal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    signal_type=signal_type,
                    confidence=confidence,
                    predicted_return=predicted_return,
                    risk_level=risk_level,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    position_size=self.max_position_size * 0.8,  # Posición más conservadora
                    metadata={
                        'zscore': current_zscore,
                        'anomaly_score': anomaly_score,
                        'strategy': 'mean_reversion'
                    }
                )
                
                if signal.confidence >= self.confidence_threshold:
                    signals.append(signal)
        
        # Señales para pares cointegrados
        signals.extend(self._generate_pairs_signals(data))
        
        return signals
    
    def _generate_pairs_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """Genera señales para pares cointegrados"""
        signals = []
        
        for pair in self.cointegration_pairs[:5]:  # Top 5 pares
            symbol1, symbol2, pvalue = pair
            
            if symbol1 not in data or symbol2 not in data:
                continue
            
            # Calcular spread
            price1 = data[symbol1]['close'].iloc[-1]
            price2 = data[symbol2]['close'].iloc[-1]
            
            # Normalizar precios
            norm_price1 = price1 / data[symbol1]['close'].mean()
            norm_price2 = price2 / data[symbol2]['close'].mean()
            
            spread = norm_price1 - norm_price2
            
            # Z-score del spread
            spread_series = (data[symbol1]['close'] / data[symbol1]['close'].mean() - 
                           data[symbol2]['close'] / data[symbol2]['close'].mean())
            
            spread_mean = spread_series.rolling(20).mean().iloc[-1]
            spread_std = spread_series.rolling(20).std().iloc[-1]
            
            if spread_std > 0:
                zscore = (spread - spread_mean) / spread_std
                
                if abs(zscore) > 2:
                    # Señales para ambos símbolos del par
                    if zscore > 2:
                        # Spread muy alto: short symbol1, long symbol2
                        signals.append(TradingSignal(
                            timestamp=datetime.now(),
                            symbol=symbol1,
                            signal_type=SignalType.SHORT,
                            confidence=0.7,
                            predicted_return=-zscore * 0.005,
                            risk_level=RiskLevel.MEDIUM,
                            stop_loss=0.02,
                            take_profit=-0.03,
                            position_size=self.max_position_size * 0.5,
                            metadata={'pair': symbol2, 'zscore': zscore, 'strategy': 'pairs_trading'}
                        ))
                        
                        signals.append(TradingSignal(
                            timestamp=datetime.now(),
                            symbol=symbol2,
                            signal_type=SignalType.LONG,
                            confidence=0.7,
                            predicted_return=zscore * 0.005,
                            risk_level=RiskLevel.MEDIUM,
                            stop_loss=-0.02,
                            take_profit=0.03,
                            position_size=self.max_position_size * 0.5,
                            metadata={'pair': symbol1, 'zscore': -zscore, 'strategy': 'pairs_trading'}
                        ))
                    
                    elif zscore < -2:
                        # Spread muy bajo: long symbol1, short symbol2
                        signals.append(TradingSignal(
                            timestamp=datetime.now(),
                            symbol=symbol1,
                            signal_type=SignalType.LONG,
                            confidence=0.7,
                            predicted_return=-zscore * 0.005,
                            risk_level=RiskLevel.MEDIUM,
                            stop_loss=-0.02,
                            take_profit=0.03,
                            position_size=self.max_position_size * 0.5,
                            metadata={'pair': symbol2, 'zscore': zscore, 'strategy': 'pairs_trading'}
                        ))
                        
                        signals.append(TradingSignal(
                            timestamp=datetime.now(),
                            symbol=symbol2,
                            signal_type=SignalType.SHORT,
                            confidence=0.7,
                            predicted_return=zscore * 0.005,
                            risk_level=RiskLevel.MEDIUM,
                            stop_loss=0.02,
                            take_profit=-0.03,
                            position_size=self.max_position_size * 0.5,
                            metadata={'pair': symbol1, 'zscore': -zscore, 'strategy': 'pairs_trading'}
                        ))
        
        return signals

class MomentumStrategy(BaseStrategy):
    """Estrategia de momentum con Deep Learning"""
    
    def __init__(self, symbols: List[str],
                 momentum_window: int = 20,
                 use_lstm: bool = True,
                 **kwargs):
        super().__init__("Momentum", symbols, **kwargs)
        self.momentum_window = momentum_window
        self.use_lstm = use_lstm
        self.sequence_length = 60  # Días de historia para LSTM
    
    def train_models(self, training_data: Dict[str, pd.DataFrame]):
        """Entrena modelos de momentum con LSTM/Transformer"""
        
        for symbol in self.symbols:
            if symbol not in training_data:
                continue
            
            logger.info(f"Entrenando modelo de momentum para {symbol}...")
            
            df = training_data[symbol]
            
            # Preparar secuencias para LSTM
            X, y = self._prepare_sequences(df)
            
            if X is None or len(X) < 100:
                logger.warning(f"Datos insuficientes para {symbol}")
                continue
            
            # Dividir datos
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Convertir a tensores
            X_train_tensor = torch.FloatTensor(X_train).to(DEVICE)
            y_train_tensor = torch.FloatTensor(y_train).to(DEVICE)
            X_val_tensor = torch.FloatTensor(X_val).to(DEVICE)
            y_val_tensor = torch.FloatTensor(y_val).to(DEVICE)
            
            # Crear DataLoader
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            
            # Crear modelo
            input_size = X.shape[2]
            
            if self.use_lstm:
                model = LSTMModel(input_size).to(DEVICE)
            else:
                model = TransformerModel(input_size).to(DEVICE)
            
            # Entrenar
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            
            best_val_loss = float('inf')
            patience = 10
            patience_counter = 0
            
            for epoch in range(100):
                # Training
                model.train()
                train_loss = 0
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs.squeeze(), batch_y)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()
                
                # Validation
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor)
                    val_loss = criterion(val_outputs.squeeze(), y_val_tensor)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Guardar mejor modelo
                    self.models[symbol] = {
                        'dl_model': model,
                        'model_type': 'lstm' if self.use_lstm else 'transformer'
                    }
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
                
                if epoch % 10 == 0:
                    logger.debug(f"Epoch {epoch}: Train Loss = {train_loss/len(train_loader):.4f}, Val Loss = {val_loss:.4f}")
            
            logger.info(f"✓ Modelo de momentum entrenado para {symbol}")
    
    def _prepare_sequences(self, df: pd.DataFrame) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Prepara secuencias para entrenamiento de LSTM/Transformer"""
        
        # Features para momentum
        features = pd.DataFrame(index=df.index)
        
        # Retornos de diferentes períodos
        for period in [1, 5, 10, 20]:
            features[f'returns_{period}d'] = df['close'].pct_change(period)
        
        # Momentum indicators
        features['roc'] = (df['close'] / df['close'].shift(self.momentum_window) - 1)
        
        # Moving averages
        for period in [10, 20, 50]:
            features[f'sma_{period}'] = df['close'].rolling(period).mean() / df['close']
        
        # Volume momentum
        if 'volume' in df.columns:
            features['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        
        # Volatilidad
        if 'realized_vol_20' in df.columns:
            features['volatility'] = df['realized_vol_20']
        
        # RSI momentum
        if 'RSI_14' in df.columns:
            features['rsi'] = df['RSI_14'] / 100
            features['rsi_momentum'] = features['rsi'].diff(5)
        
        # Eliminar NaN
        features = features.fillna(0)
        
        # Crear secuencias
        X, y = [], []
        
        for i in range(self.sequence_length, len(features) - self.momentum_window):
            X.append(features.iloc[i-self.sequence_length:i].values)
            # Target: retorno acumulado de los próximos momentum_window días
            future_return = df['log_returns'].iloc[i:i+self.momentum_window].sum()
            y.append(future_return)
        
        if len(X) == 0:
            return None, None
        
        return np.array(X), np.array(y)
    
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """Genera señales de momentum"""
        signals = []
        
        for symbol in self.symbols:
            if symbol not in data or symbol not in self.models:
                continue
            
            df = data[symbol]
            
            # Preparar secuencia actual
            X, _ = self._prepare_sequences(df)
            
            if X is None or len(X) == 0:
                continue
            
            # Última secuencia
            last_sequence = torch.FloatTensor(X[-1:]).to(DEVICE)
            
            # Predicción del modelo
            model = self.models[symbol]['dl_model']
            model.eval()
            
            with torch.no_grad():
                prediction = model(last_sequence).cpu().numpy()[0, 0]
            
            # Calcular momentum clásico también
            classic_momentum = df['close'].pct_change(self.momentum_window).iloc[-1]
            
            # Combinar predicciones
            combined_signal = prediction * 0.7 + classic_momentum * 0.3
            
            # Generar señal
            if abs(combined_signal) > 0.01:  # Umbral mínimo
                if combined_signal > 0:
                    signal_type = SignalType.STRONG_LONG if combined_signal > 0.03 else SignalType.LONG
                else:
                    signal_type = SignalType.STRONG_SHORT if combined_signal < -0.03 else SignalType.SHORT
                
                # Confianza basada en fuerza del momentum
                confidence = min(abs(combined_signal) * 20, 1.0)
                
                # Ajustar por tendencia
                sma_20 = df['SMA_20'].iloc[-1] if 'SMA_20' in df.columns else df['close'].rolling(20).mean().iloc[-1]
                sma_50 = df['SMA_50'].iloc[-1] if 'SMA_50' in df.columns else df['close'].rolling(50).mean().iloc[-1]
                
                if sma_20 > sma_50 and signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
                    confidence *= 1.2  # Boost para momentum alineado con tendencia
                elif sma_20 < sma_50 and signal_type in [SignalType.SHORT, SignalType.STRONG_SHORT]:
                    confidence *= 1.2
                else:
                    confidence *= 0.8  # Penalización por ir contra tendencia
                
                confidence = min(confidence, 1.0)
                
                # Risk level basado en volatilidad
                current_vol = df['realized_vol_20'].iloc[-1] if 'realized_vol_20' in df.columns else 0.02
                
                if current_vol > 0.25:
                    risk_level = RiskLevel.EXTREME
                elif current_vol > 0.15:
                    risk_level = RiskLevel.HIGH
                else:
                    risk_level = RiskLevel.MEDIUM
                
                # Stop loss y take profit para momentum
                atr = df['ATR_14'].iloc[-1] if 'ATR_14' in df.columns else df['close'].rolling(14).std().iloc[-1]
                
                if signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
                    stop_loss = -atr * 2.5  # Stop más amplio para momentum
                    take_profit = atr * 4  # Target más ambicioso
                else:
                    stop_loss = atr * 2.5
                    take_profit = -atr * 4
                
                signal = TradingSignal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    signal_type=signal_type,
                    confidence=confidence,
                    predicted_return=combined_signal,
                    risk_level=risk_level,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    position_size=self.max_position_size,
                    metadata={
                        'dl_prediction': float(prediction),
                        'classic_momentum': classic_momentum,
                        'model_type': self.models[symbol]['model_type'],
                        'strategy': 'momentum'
                    }
                )
                
                if signal.confidence >= self.confidence_threshold:
                    signals.append(signal)
        
        return signals

class NetworkBasedStrategy(BaseStrategy):
    """Estrategia basada en análisis de redes y correlaciones"""
    
    def __init__(self, symbols: List[str],
                 correlation_threshold: float = 0.6,
                 **kwargs):
        super().__init__("NetworkBased", symbols, **kwargs)
        self.correlation_threshold = correlation_threshold
        self.network_metrics = {}
    
    def train_models(self, training_data: Dict[str, pd.DataFrame]):
        """Analiza la estructura de red del mercado"""
        
        logger.info("Analizando estructura de red del mercado...")
        
        # Preparar retornos
        returns_dict = {}
        for symbol, df in training_data.items():
            if 'log_returns' in df.columns:
                returns_dict[symbol] = df['log_returns']
        
        if len(returns_dict) < 3:
            logger.warning("Insuficientes activos para análisis de red")
            return
        
        # Crear DataFrame de retornos
        returns_df = pd.DataFrame(returns_dict).dropna()
        
        # Análisis de red
        network_results = network_analysis.analyze_portfolio_network(
            returns_df,
            correlation_threshold=self.correlation_threshold
        )
        
        self.network_metrics = network_results
        
        # Identificar activos influyentes
        influential = network_results.get('influential_assets', {})
        self.influential_assets = influential.get('composite', [])
        
        # Guardar métricas de centralidad
        centrality = network_results.get('centrality', {})
        
        for symbol in self.symbols:
            if symbol in centrality.get('pagerank', {}):
                self.models[symbol] = {
                    'centrality': {
                        'pagerank': centrality['pagerank'][symbol],
                        'betweenness': centrality.get('betweenness', {}).get(symbol, 0),
                        'eigenvector': centrality.get('eigenvector', {}).get(symbol, 0)
                    }
                }
        
        logger.info(f"✓ Análisis de red completado. Activos influyentes: {self.influential_assets[:3]}")
    
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """Genera señales basadas en la estructura de red"""
        signals = []
        
        # Análisis de red actual
        returns_dict = {}
        for symbol, df in data.items():
            if 'log_returns' in df.columns:
                returns_dict[symbol] = df['log_returns'].iloc[-252:]  # Último año
        
        if len(returns_dict) < 3:
            return signals
        
        returns_df = pd.DataFrame(returns_dict).dropna()
        
        # Análisis rápido de red
        current_network = network_analysis.builder.build_correlation_network(
            returns_df.iloc[-60:],  # Últimos 60 días
            threshold=self.correlation_threshold
        )
        
        # Calcular métricas actuales
        current_centrality = network_analysis.metrics.calculate_centrality_measures(
            current_network,
            parallel=False  # Más rápido para red pequeña
        )
        
        for symbol in self.symbols:
            if symbol not in data or symbol not in self.models:
                continue
            
            df = data[symbol]
            
            # Comparar centralidad actual vs histórica
            hist_centrality = self.models[symbol].get('centrality', {})
            
            if symbol in current_centrality.index:
                current_pagerank = current_centrality.loc[symbol, 'pagerank']
                hist_pagerank = hist_centrality.get('pagerank', current_pagerank)
                
                centrality_change = (current_pagerank - hist_pagerank) / hist_pagerank if hist_pagerank > 0 else 0
                
                # Señales basadas en cambios de centralidad
                signal_type = None
                confidence = 0
                
                if centrality_change > 0.2:  # Aumento significativo de importancia
                    signal_type = SignalType.LONG
                    confidence = min(centrality_change * 2, 1.0) * 0.8
                    
                elif centrality_change < -0.2:  # Disminución de importancia
                    signal_type = SignalType.SHORT
                    confidence = min(abs(centrality_change) * 2, 1.0) * 0.7
                
                # Ajustar por posición en la red
                if symbol in self.influential_assets[:3]:
                    # Activos muy influyentes
                    if signal_type == SignalType.LONG:
                        confidence *= 1.3  # Boost para líderes del mercado
                
                # Detectar desconexión de la red (crisis potencial)
                degree = current_network.degree(symbol) if current_network.has_node(symbol) else 0
                avg_degree = sum(d for n, d in current_network.degree()) / current_network.number_of_nodes() if current_network.number_of_nodes() > 0 else 1
                
                if degree < avg_degree * 0.5:  # Activo desconectándose
                    signal_type = SignalType.SHORT
                    confidence = 0.8
                    risk_level = RiskLevel.HIGH
                else:
                    risk_level = RiskLevel.MEDIUM
                
                if signal_type and confidence > self.confidence_threshold:
                    # Stop loss y take profit
                    atr = df['ATR_14'].iloc[-1] if 'ATR_14' in df.columns else df['close'].rolling(14).std().iloc[-1]
                    
                    if signal_type == SignalType.LONG:
                        stop_loss = -atr * 2
                        take_profit = atr * 3
                        predicted_return = centrality_change * 0.05
                    else:
                        stop_loss = atr * 2
                        take_profit = -atr * 3
                        predicted_return = centrality_change * 0.05
                    
                    signal = TradingSignal(
                        timestamp=datetime.now(),
                        symbol=symbol,
                        signal_type=signal_type,
                        confidence=min(confidence, 1.0),
                        predicted_return=predicted_return,
                        risk_level=risk_level,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        position_size=self.max_position_size * 0.9,
                        metadata={
                            'centrality_change': centrality_change,
                            'current_pagerank': current_pagerank,
                            'network_degree': degree,
                            'is_influential': symbol in self.influential_assets,
                            'strategy': 'network_based'
                        }
                    )
                    
                    signals.append(signal)
        
        # Señal de riesgo sistémico
        systemic_risk = self.network_metrics.get('systemic_risk', {})
        if systemic_risk.get('systemic_risk_score', 0) > 0.7:
            # Alto riesgo sistémico - señal defensiva
            for symbol in self.influential_assets[:2]:  # Short los más influyentes
                if symbol in data:
                    signals.append(TradingSignal(
                        timestamp=datetime.now(),
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        confidence=0.75,
                        predicted_return=-0.02,
                        risk_level=RiskLevel.EXTREME,
                        stop_loss=0.03,
                        take_profit=-0.05,
                        position_size=self.max_position_size * 0.5,
                        metadata={
                            'reason': 'systemic_risk_high',
                            'risk_score': systemic_risk.get('systemic_risk_score'),
                            'strategy': 'network_based'
                        }
                    ))
        
        return signals

class EconophysicsStrategy(BaseStrategy):
    """Estrategia basada en análisis de econofísica y teoría del caos"""
    
    def __init__(self, symbols: List[str], **kwargs):
        super().__init__("Econophysics", symbols, **kwargs)
        self.chaos_metrics = {}
        self.fractal_dimensions = {}
    
    def train_models(self, training_data: Dict[str, pd.DataFrame]):
        """Analiza propiedades de econofísica del mercado"""
        
        logger.info("Ejecutando análisis de econofísica...")
        
        for symbol in self.symbols:
            if symbol not in training_data:
                continue
            
            df = training_data[symbol]
            
            # Análisis de econofísica
            eco_results = econophysics_analysis.run_complete_analysis(
                df,
                parallel=True
            )
            
            # Guardar métricas clave
            self.chaos_metrics[symbol] = eco_results.get('chaos', {})
            self.fractal_dimensions[symbol] = eco_results.get('fractal', {})
            
            # Modelo basado en complejidad
            complexity = eco_results.get('complexity_metrics', {})
            
            self.models[symbol] = {
                'lyapunov': eco_results['chaos'].get('lyapunov', {}).get('lyapunov', 0),
                'is_chaotic': eco_results['chaos'].get('lyapunov', {}).get('is_chaotic', False),
                'fractal_dim': eco_results['fractal'].get('dimensions', {}).get('average_dimension', 1.5),
                'is_multifractal': eco_results['fractal'].get('multifractal', {}).get('is_multifractal', False),
                'exhibits_soc': eco_results.get('soc', {}).get('exhibits_soc', False),
                'complexity_score': complexity.get('total_complexity_score', 0.5)
            }
            
            logger.info(f"✓ Análisis de econofísica completado para {symbol}")
    
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """Genera señales basadas en econofísica"""
        signals = []
        
        for symbol in self.symbols:
            if symbol not in data or symbol not in self.models:
                continue
            
            df = data[symbol]
            model = self.models[symbol]
            
            # Análisis rápido de caos en ventana reciente
            recent_series = df['close'].iloc[-100:]
            
            # Calcular Lyapunov actual
            current_lyapunov = econophysics_analysis.chaos.calculate_lyapunov_exponent(
                recent_series
            )
            
            # Comparar con histórico
            hist_lyapunov = model['lyapunov']
            lyapunov_change = current_lyapunov.get('lyapunov', 0) - hist_lyapunov
            
            signal_type = None
            confidence = 0
            risk_level = RiskLevel.MEDIUM
            
            # Sistema volviéndose caótico
            if lyapunov_change > 0.05 and current_lyapunov.get('is_chaotic', False):
                # Sistema entrando en caos - reducir exposición
                signal_type = SignalType.SHORT
                confidence = 0.7
                risk_level = RiskLevel.HIGH
                
            # Sistema estabilizándose
            elif lyapunov_change < -0.05 and not current_lyapunov.get('is_chaotic', False):
                # Sistema estabilizándose - oportunidad de entrada
                signal_type = SignalType.LONG
                confidence = 0.75
                risk_level = RiskLevel.LOW
            
            # Criticalidad auto-organizada
            if model['exhibits_soc']:
                # Sistema en estado crítico - prepararse para avalancha
                if df['realized_vol_20'].iloc[-1] < df['realized_vol_20'].rolling(60).mean().iloc[-1]:
                    # Calma antes de la tormenta
                    signal_type = SignalType.SHORT
                    confidence = max(confidence, 0.65)
                    risk_level = RiskLevel.EXTREME
            
            # Análisis multifractal
            if model['is_multifractal']:
                # Mercado multifractal - usar estrategia adaptativa
                complexity_score = model['complexity_score']
                
                if complexity_score > 0.7:
                    # Alta complejidad - reducir posiciones
                    if signal_type != SignalType.SHORT:
                        signal_type = SignalType.NEUTRAL
                    confidence *= 0.8
                else:
                    # Baja complejidad - aumentar confianza
                    confidence *= 1.2
            
            confidence = min(confidence, 1.0)
            
            if signal_type and confidence >= self.confidence_threshold:
                # Horizonte de predictibilidad
                predictability_horizon = current_lyapunov.get('predictability_horizon', 10)
                
                # Ajustar take profit basado en horizonte
                atr = df['ATR_14'].iloc[-1] if 'ATR_14' in df.columns else df['close'].rolling(14).std().iloc[-1]
                
                if signal_type == SignalType.LONG:
                    stop_loss = -atr * 2
                    # Take profit más conservador si horizonte es corto
                    take_profit = atr * min(3, predictability_horizon / 5)
                    predicted_return = 0.02 * (1 - model['complexity_score'])
                else:
                    stop_loss = atr * 2
                    take_profit = -atr * min(3, predictability_horizon / 5)
                    predicted_return = -0.02 * model['complexity_score']
                
                signal = TradingSignal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    signal_type=signal_type,
                    confidence=confidence,
                    predicted_return=predicted_return,
                    risk_level=risk_level,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    position_size=self.max_position_size * (1 - model['complexity_score'] * 0.5),
                    metadata={
                        'lyapunov_current': current_lyapunov.get('lyapunov', 0),
                        'lyapunov_change': lyapunov_change,
                        'is_chaotic': current_lyapunov.get('is_chaotic', False),
                        'predictability_horizon': predictability_horizon,
                        'complexity_score': model['complexity_score'],
                        'strategy': 'econophysics'
                    }
                )
                
                signals.append(signal)
        
        return signals

class HybridAdaptiveStrategy(BaseStrategy):
    """Estrategia híbrida que combina todos los análisis y se adapta al régimen del mercado"""
    
    def __init__(self, symbols: List[str], **kwargs):
        super().__init__("HybridAdaptive", symbols, **kwargs)
        
        # Sub-estrategias
        self.strategies = {
            'mean_reversion': MeanReversionStrategy(symbols, **kwargs),
            'momentum': MomentumStrategy(symbols, **kwargs),
            'network': NetworkBasedStrategy(symbols, **kwargs),
            'econophysics': EconophysicsStrategy(symbols, **kwargs)
        }
        
        # Pesos adaptativos para cada estrategia
        self.strategy_weights = {
            'mean_reversion': 0.25,
            'momentum': 0.25,
            'network': 0.25,
            'econophysics': 0.25
        }
        
        self.current_regime = 'neutral'
    
    def train_models(self, training_data: Dict[str, pd.DataFrame]):
        """Entrena todos los modelos y detecta régimen del mercado"""
        
        logger.info("Entrenando estrategia híbrida adaptativa...")
        
        # Entrenar todas las sub-estrategias en paralelo
        with ThreadPoolExecutor(max_workers=len(self.strategies)) as executor:
            futures = []
            for name, strategy in self.strategies.items():
                future = executor.submit(strategy.train_models, training_data)
                futures.append((name, future))
            
            for name, future in futures:
                try:
                    future.result()
                    logger.info(f"✓ Sub-estrategia {name} entrenada")
                except Exception as e:
                    logger.error(f"Error entrenando {name}: {e}")
        
        # Detectar régimen del mercado
        self._detect_market_regime(training_data)
        
        # Ajustar pesos según rendimiento histórico
        self._optimize_strategy_weights(training_data)
    
    def _detect_market_regime(self, data: Dict[str, pd.DataFrame]):
        """Detecta el régimen actual del mercado"""
        
        # Usar el primer símbolo como proxy del mercado
        if self.symbols:
            market_data = data.get(self.symbols[0])
            if market_data is not None:
                # Análisis estadístico para detectar régimen
                regime_results = statistical_analysis.regime.detect_markov_regimes(
                    market_data['log_returns'].dropna()
                )
                
                current_regime_idx = regime_results.get('current_regime', 1)
                regime_names = regime_results.get('regime_names', {})
                
                self.current_regime = regime_names.get(f'regime_{current_regime_idx}', 'Neutral').lower()
                
                logger.info(f"Régimen de mercado detectado: {self.current_regime}")
    
    def _optimize_strategy_weights(self, training_data: Dict[str, pd.DataFrame]):
        """Optimiza pesos de estrategias basado en rendimiento histórico"""
        
        # Simular rendimiento de cada estrategia
        strategy_returns = {}
        
        for name, strategy in self.strategies.items():
            try:
                # Backtest rápido
                performance = strategy.backtest(training_data, initial_capital=100000)
                strategy_returns[name] = performance.sharpe_ratio
            except:
                strategy_returns[name] = 0
        
        # Calcular pesos óptimos (normalizar Sharpe ratios)
        total_sharpe = sum(max(0, sr) for sr in strategy_returns.values())
        
        if total_sharpe > 0:
            for name in self.strategy_weights:
                self.strategy_weights[name] = max(0, strategy_returns.get(name, 0)) / total_sharpe
        
        # Ajustar pesos según régimen
        if self.current_regime == 'bear':
            self.strategy_weights['mean_reversion'] *= 1.5
            self.strategy_weights['momentum'] *= 0.5
            self.strategy_weights['econophysics'] *= 1.2
        elif self.current_regime == 'bull':
            self.strategy_weights['momentum'] *= 1.5
            self.strategy_weights['mean_reversion'] *= 0.7
            self.strategy_weights['network'] *= 1.2
        
        # Normalizar pesos
        total_weight = sum(self.strategy_weights.values())
        for name in self.strategy_weights:
            self.strategy_weights[name] /= total_weight
        
        logger.info(f"Pesos optimizados: {self.strategy_weights}")
    
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """Genera señales combinando todas las estrategias con pesos adaptativos"""
        
        all_signals = {}
        
        # Recolectar señales de todas las estrategias
        for name, strategy in self.strategies.items():
            try:
                signals = strategy.generate_signals(data)
                all_signals[name] = signals
            except Exception as e:
                logger.error(f"Error generando señales de {name}: {e}")
                all_signals[name] = []
        
        # Combinar señales por símbolo
        combined_signals = {}
        
        for name, signals in all_signals.items():
            weight = self.strategy_weights[name]
            
            for signal in signals:
                symbol = signal.symbol
                
                if symbol not in combined_signals:
                    combined_signals[symbol] = {
                        'votes_long': 0,
                        'votes_short': 0,
                        'total_confidence': 0,
                        'predicted_returns': [],
                        'stop_losses': [],
                        'take_profits': [],
                        'metadata': {}
                    }
                
                # Votar según el tipo de señal
                if signal.signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
                    combined_signals[symbol]['votes_long'] += weight * signal.confidence
                elif signal.signal_type in [SignalType.SHORT, SignalType.STRONG_SHORT]:
                    combined_signals[symbol]['votes_short'] += weight * signal.confidence
                
                combined_signals[symbol]['total_confidence'] += weight * signal.confidence
                combined_signals[symbol]['predicted_returns'].append(signal.predicted_return * weight)
                combined_signals[symbol]['stop_losses'].append(signal.stop_loss)
                combined_signals[symbol]['take_profits'].append(signal.take_profit)
                combined_signals[symbol]['metadata'][name] = signal.metadata
        
        # Crear señales finales
        final_signals = []
        
        for symbol, combo in combined_signals.items():
            # Determinar dirección
            if combo['votes_long'] > combo['votes_short'] * 1.2:
                signal_type = SignalType.STRONG_LONG if combo['votes_long'] > 0.7 else SignalType.LONG
            elif combo['votes_short'] > combo['votes_long'] * 1.2:
                signal_type = SignalType.STRONG_SHORT if combo['votes_short'] > 0.7 else SignalType.SHORT
            else:
                continue  # No hay consenso claro
            
            # Calcular métricas promedio ponderadas
            avg_predicted_return = sum(combo['predicted_returns'])
            avg_confidence = combo['total_confidence'] / len(self.strategies)
            
            # Stop loss y take profit conservadores (usar el más ajustado)
            if signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
                stop_loss = max(combo['stop_losses'])  # Más conservador
                take_profit = np.median(combo['take_profits'])
            else:
                stop_loss = min(combo['stop_losses'])
                take_profit = np.median(combo['take_profits'])
            
            # Determinar riesgo
            if self.current_regime == 'bear':
                risk_level = RiskLevel.HIGH
            elif self.current_regime == 'bull':
                risk_level = RiskLevel.MEDIUM
            else:
                risk_level = RiskLevel.MEDIUM
            
            signal = TradingSignal(
                timestamp=datetime.now(),
                symbol=symbol,
                signal_type=signal_type,
                confidence=min(avg_confidence, 1.0),
                predicted_return=avg_predicted_return,
                risk_level=risk_level,
                stop_loss=stop_loss,
                take_profit=take_profit,
                position_size=self.max_position_size * min(avg_confidence, 1.0),
                metadata={
                    'strategy': 'hybrid_adaptive',
                    'regime': self.current_regime,
                    'strategy_weights': self.strategy_weights,
                    'sub_strategies': combo['metadata']
                }
            )
            
            if signal.confidence >= self.confidence_threshold:
                final_signals.append(signal)
        
        return final_signals

# Registro de estrategias disponibles
STRATEGY_REGISTRY = {
    'mean_reversion': MeanReversionStrategy,
    'momentum': MomentumStrategy,
    'network_based': NetworkBasedStrategy,
    'econophysics': EconophysicsStrategy,
    'hybrid_adaptive': HybridAdaptiveStrategy
}

def create_advanced_strategy(strategy_type: str, symbols: List[str], **kwargs) -> BaseStrategy:
    """
    Factory para crear estrategias avanzadas
    
    Args:
        strategy_type: Tipo de estrategia
        symbols: Lista de símbolos
        **kwargs: Parámetros adicionales
    
    Returns:
        Instancia de estrategia
    """
    if strategy_type not in STRATEGY_REGISTRY:
        raise ValueError(f"Estrategia '{strategy_type}' no encontrada. Disponibles: {list(STRATEGY_REGISTRY.keys())}")
    
    return STRATEGY_REGISTRY[strategy_type](symbols, **kwargs)

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DE ESTRATEGIAS AVANZADAS ===")
    
    # Configuración
    test_symbols = ['AAPL', 'MSFT', 'GOOGL', 'NVDA']
    
    # Probar estrategia híbrida
    strategy = create_advanced_strategy(
        'hybrid_adaptive',
        test_symbols,
        lookback_period=252,
        confidence_threshold=0.6
    )
    
    print(f"\n📊 Estrategia: {strategy.name}")
    print(f"Sub-estrategias: {list(strategy.strategies.keys())}")
    print(f"Régimen actual: {strategy.current_regime}")
    
    print("\n✅ Test completado")
# src/strategies/base.py
"""
Sistema base de estrategias de trading con Machine Learning
Arquitectura extensible para múltiples estrategias con paralelización
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
import warnings
import pickle
import json

# Machine Learning
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import Ridge, Lasso, ElasticNet
import optuna  # Para optimización de hiperparámetros

# Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Importar módulos del sistema
from src.core.config_manager import config_manager, data_cache
from src.data.processor import data_processor
from src.analysis.statistical import statistical_analysis
from src.analysis.network import network_analysis
from src.analysis.econophysics import econophysics_analysis

# Configuración
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

NUM_CORES = mp.cpu_count()
MAX_WORKERS = max(1, NUM_CORES - 1)

# Configurar dispositivo para PyTorch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"PyTorch usando dispositivo: {DEVICE}")

class SignalType(Enum):
    """Tipos de señales de trading"""
    LONG = 1
    SHORT = -1
    NEUTRAL = 0
    STRONG_LONG = 2
    STRONG_SHORT = -2

class RiskLevel(Enum):
    """Niveles de riesgo"""
    LOW = 0.5
    MEDIUM = 1.0
    HIGH = 1.5
    EXTREME = 2.0

@dataclass
class TradingSignal:
    """Estructura de una señal de trading"""
    timestamp: datetime
    symbol: str
    signal_type: SignalType
    confidence: float
    predicted_return: float
    risk_level: RiskLevel
    stop_loss: float
    take_profit: float
    position_size: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convierte la señal a diccionario"""
        return {
            'timestamp': self.timestamp.isoformat(),
            'symbol': self.symbol,
            'signal_type': self.signal_type.value,
            'confidence': self.confidence,
            'predicted_return': self.predicted_return,
            'risk_level': self.risk_level.value,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'position_size': self.position_size,
            'metadata': self.metadata
        }

@dataclass
class StrategyPerformance:
    """Métricas de rendimiento de una estrategia"""
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win: float
    avg_loss: float
    calmar_ratio: float
    sortino_ratio: float
    
    def to_dict(self) -> Dict:
        """Convierte las métricas a diccionario"""
        return {
            'total_return': self.total_return,
            'sharpe_ratio': self.sharpe_ratio,
            'max_drawdown': self.max_drawdown,
            'win_rate': self.win_rate,
            'profit_factor': self.profit_factor,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'avg_win': self.avg_win,
            'avg_loss': self.avg_loss,
            'calmar_ratio': self.calmar_ratio,
            'sortino_ratio': self.sortino_ratio
        }

class BaseStrategy(ABC):
    """Clase base abstracta para todas las estrategias de trading"""
    
    def __init__(self, 
                 name: str,
                 symbols: List[str],
                 lookback_period: int = 252,
                 confidence_threshold: float = 0.6,
                 max_position_size: float = 0.1,
                 use_ml: bool = True,
                 use_parallel: bool = True):
        """
        Inicializa la estrategia base
        
        Args:
            name: Nombre de la estrategia
            symbols: Lista de símbolos a operar
            lookback_period: Período de datos históricos a usar
            confidence_threshold: Umbral mínimo de confianza para señales
            max_position_size: Tamaño máximo de posición (% del portfolio)
            use_ml: Si usar Machine Learning
            use_parallel: Si usar procesamiento paralelo
        """
        self.name = name
        self.symbols = symbols
        self.lookback_period = lookback_period
        self.confidence_threshold = confidence_threshold
        self.max_position_size = max_position_size
        self.use_ml = use_ml
        self.use_parallel = use_parallel
        
        # Configuración
        self.config = config_manager.config
        self.cache = data_cache
        
        # Modelos ML
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        
        # Historial
        self.signal_history = []
        self.performance_history = []
        
        # Pool de workers
        if use_parallel:
            self.executor = ProcessPoolExecutor(max_workers=MAX_WORKERS)
        
        logger.info(f"Estrategia {name} inicializada con {len(symbols)} símbolos")
    
    @abstractmethod
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """
        Genera señales de trading (debe ser implementado por cada estrategia)
        
        Args:
            data: Diccionario con DataFrames de datos por símbolo
        
        Returns:
            Lista de señales de trading
        """
        pass
    
    @abstractmethod
    def train_models(self, training_data: Dict[str, pd.DataFrame]):
        """
        Entrena modelos ML específicos de la estrategia
        
        Args:
            training_data: Datos de entrenamiento por símbolo
        """
        pass
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepara features para ML (puede ser sobrescrito por estrategias específicas)
        
        Args:
            df: DataFrame con datos procesados
        
        Returns:
            DataFrame con features para ML
        """
        features = pd.DataFrame(index=df.index)
        
        # Features técnicos básicos
        if 'RSI_14' in df.columns:
            features['rsi'] = df['RSI_14']
            features['rsi_oversold'] = (df['RSI_14'] < 30).astype(int)
            features['rsi_overbought'] = (df['RSI_14'] > 70).astype(int)
        
        if 'SMA_20' in df.columns and 'SMA_50' in df.columns:
            features['sma_ratio'] = df['SMA_20'] / df['SMA_50']
            features['price_to_sma20'] = df['close'] / df['SMA_20']
        
        if 'ATR_14' in df.columns:
            features['atr_normalized'] = df['ATR_14'] / df['close']
        
        # Features de volatilidad
        if 'realized_vol_20' in df.columns:
            features['volatility'] = df['realized_vol_20']
            features['vol_change'] = df['realized_vol_20'].pct_change()
        
        # Features de momentum
        if 'log_returns' in df.columns:
            features['returns_1d'] = df['log_returns']
            features['returns_5d'] = df['log_returns'].rolling(5).sum()
            features['returns_20d'] = df['log_returns'].rolling(20).sum()
        
        # Features de microestructura
        if 'volume' in df.columns:
            features['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
            features['volume_trend'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()
        
        # Features de régimen de mercado
        if 'zscore_20' in df.columns:
            features['zscore'] = df['zscore_20']
        
        # Limpiar NaN
        features = features.fillna(method='ffill').fillna(0)
        
        return features
    
    def calculate_position_size(self, signal: TradingSignal, 
                              current_portfolio_value: float,
                              current_positions: Dict[str, float]) -> float:
        """
        Calcula el tamaño óptimo de posición usando Kelly Criterion modificado
        
        Args:
            signal: Señal de trading
            current_portfolio_value: Valor actual del portfolio
            current_positions: Posiciones actuales
        
        Returns:
            Tamaño de posición en unidades monetarias
        """
        # Kelly Criterion: f = (p * b - q) / b
        # donde p = probabilidad de ganar, q = 1-p, b = ratio ganancia/pérdida
        
        p = signal.confidence
        q = 1 - p
        
        # Estimar ratio ganancia/pérdida
        expected_gain = abs(signal.take_profit)
        expected_loss = abs(signal.stop_loss)
        
        if expected_loss > 0:
            b = expected_gain / expected_loss
        else:
            b = 2  # Default ratio
        
        # Kelly fraction
        kelly_fraction = (p * b - q) / b if b > 0 else 0
        
        # Aplicar Kelly conservador (25% del Kelly completo)
        conservative_kelly = kelly_fraction * 0.25
        
        # Limitar por configuración
        max_fraction = self.max_position_size
        
        # Ajustar por nivel de riesgo
        risk_adjustment = 1.0 / signal.risk_level.value
        
        # Calcular tamaño final
        position_fraction = min(conservative_kelly * risk_adjustment, max_fraction)
        position_fraction = max(position_fraction, 0)  # No negativo
        
        # Convertir a unidades monetarias
        position_size = position_fraction * current_portfolio_value
        
        # Verificar exposición total
        total_exposure = sum(abs(pos) for pos in current_positions.values())
        if total_exposure + position_size > current_portfolio_value * 0.95:
            # Limitar exposición total al 95%
            position_size = max(0, current_portfolio_value * 0.95 - total_exposure)
        
        return position_size
    
    def calculate_risk_metrics(self, signal: TradingSignal, 
                              volatility: float,
                              support_resistance: Tuple[float, float]) -> Dict[str, float]:
        """
        Calcula métricas de riesgo para la señal
        
        Args:
            signal: Señal de trading
            volatility: Volatilidad actual
            support_resistance: Niveles de soporte y resistencia
        
        Returns:
            Diccionario con métricas de riesgo
        """
        support, resistance = support_resistance
        
        # Stop loss basado en ATR
        atr_multiplier = 2.0 if signal.risk_level == RiskLevel.LOW else 1.5
        stop_distance = volatility * atr_multiplier
        
        # Take profit basado en ratio riesgo/recompensa
        risk_reward_ratio = 2.0 if signal.confidence > 0.7 else 1.5
        
        if signal.signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
            stop_loss = -stop_distance
            take_profit = stop_distance * risk_reward_ratio
            
            # Ajustar por soporte/resistencia
            if support > 0:
                stop_loss = max(stop_loss, -abs(1 - support))
            if resistance > 0:
                take_profit = min(take_profit, abs(resistance - 1))
        else:
            stop_loss = stop_distance
            take_profit = -stop_distance * risk_reward_ratio
            
            # Ajustar por soporte/resistencia
            if resistance > 0:
                stop_loss = min(stop_loss, abs(resistance - 1))
            if support > 0:
                take_profit = max(take_profit, -abs(1 - support))
        
        return {
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'risk_reward_ratio': abs(take_profit / stop_loss) if stop_loss != 0 else 0,
            'max_loss': abs(stop_loss) * signal.position_size,
            'expected_profit': take_profit * signal.position_size * signal.confidence
        }
    
    def backtest(self, historical_data: Dict[str, pd.DataFrame],
                initial_capital: float = 100000) -> StrategyPerformance:
        """
        Realiza backtesting de la estrategia
        
        Args:
            historical_data: Datos históricos por símbolo
            initial_capital: Capital inicial
        
        Returns:
            Métricas de rendimiento
        """
        portfolio_value = initial_capital
        positions = {}
        trades = []
        equity_curve = [initial_capital]
        
        # Generar señales históricas
        all_dates = pd.date_range(
            min(df.index.min() for df in historical_data.values()),
            max(df.index.max() for df in historical_data.values()),
            freq='D'
        )
        
        for date in all_dates:
            # Obtener datos hasta la fecha actual
            current_data = {}
            for symbol, df in historical_data.items():
                mask = df.index <= date
                if mask.any():
                    current_data[symbol] = df[mask]
            
            if not current_data:
                continue
            
            # Generar señales
            signals = self.generate_signals(current_data)
            
            # Ejecutar señales
            for signal in signals:
                if signal.confidence < self.confidence_threshold:
                    continue
                
                # Abrir posición
                if signal.signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
                    positions[signal.symbol] = signal.position_size
                    trades.append({
                        'date': date,
                        'symbol': signal.symbol,
                        'type': 'BUY',
                        'size': signal.position_size,
                        'price': current_data[signal.symbol]['close'].iloc[-1]
                    })
                elif signal.signal_type in [SignalType.SHORT, SignalType.STRONG_SHORT]:
                    positions[signal.symbol] = -signal.position_size
                    trades.append({
                        'date': date,
                        'symbol': signal.symbol,
                        'type': 'SELL',
                        'size': signal.position_size,
                        'price': current_data[signal.symbol]['close'].iloc[-1]
                    })
            
            # Actualizar valor del portfolio
            current_value = initial_capital
            for symbol, position in positions.items():
                if symbol in current_data:
                    current_price = current_data[symbol]['close'].iloc[-1]
                    current_value += position * current_price
            
            equity_curve.append(current_value)
            portfolio_value = current_value
        
        # Calcular métricas
        equity_curve = np.array(equity_curve)
        returns = np.diff(equity_curve) / equity_curve[:-1]
        
        # Métricas básicas
        total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0]
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        
        # Drawdown
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        # Análisis de trades
        winning_trades = [t for t in trades if t.get('pnl', 0) > 0]
        losing_trades = [t for t in trades if t.get('pnl', 0) < 0]
        
        win_rate = len(winning_trades) / len(trades) if trades else 0
        avg_win = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([abs(t['pnl']) for t in losing_trades]) if losing_trades else 0
        profit_factor = (avg_win * len(winning_trades)) / (avg_loss * len(losing_trades)) if avg_loss > 0 and losing_trades else 0
        
        # Ratios adicionales
        downside_returns = returns[returns < 0]
        sortino_ratio = np.mean(returns) / np.std(downside_returns) * np.sqrt(252) if len(downside_returns) > 0 else 0
        calmar_ratio = total_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        return StrategyPerformance(
            total_return=total_return,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            profit_factor=profit_factor,
            total_trades=len(trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            avg_win=avg_win,
            avg_loss=avg_loss,
            calmar_ratio=calmar_ratio,
            sortino_ratio=sortino_ratio
        )
    
    def optimize_hyperparameters(self, training_data: Dict[str, pd.DataFrame],
                                n_trials: int = 50) -> Dict[str, Any]:
        """
        Optimiza hiperparámetros usando Optuna
        
        Args:
            training_data: Datos de entrenamiento
            n_trials: Número de pruebas de optimización
        
        Returns:
            Mejores hiperparámetros encontrados
        """
        def objective(trial):
            # Hiperparámetros a optimizar (ejemplo)
            self.confidence_threshold = trial.suggest_float('confidence_threshold', 0.5, 0.9)
            self.max_position_size = trial.suggest_float('max_position_size', 0.05, 0.25)
            
            # Entrenar y evaluar
            self.train_models(training_data)
            performance = self.backtest(training_data)
            
            # Optimizar Sharpe Ratio
            return performance.sharpe_ratio
        
        # Crear estudio de Optuna
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, n_jobs=MAX_WORKERS)
        
        # Mejores parámetros
        best_params = study.best_params
        logger.info(f"Mejores hiperparámetros encontrados: {best_params}")
        
        # Aplicar mejores parámetros
        self.confidence_threshold = best_params['confidence_threshold']
        self.max_position_size = best_params['max_position_size']
        
        return best_params
    
    def save_model(self, filepath: str):
        """Guarda el modelo entrenado"""
        model_data = {
            'name': self.name,
            'models': self.models,
            'scalers': self.scalers,
            'feature_importance': self.feature_importance,
            'config': {
                'symbols': self.symbols,
                'lookback_period': self.lookback_period,
                'confidence_threshold': self.confidence_threshold,
                'max_position_size': self.max_position_size
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Modelo guardado en {filepath}")
    
    def load_model(self, filepath: str):
        """Carga un modelo guardado"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.models = model_data['models']
        self.scalers = model_data['scalers']
        self.feature_importance = model_data['feature_importance']
        
        # Actualizar configuración
        config = model_data['config']
        self.symbols = config['symbols']
        self.lookback_period = config['lookback_period']
        self.confidence_threshold = config['confidence_threshold']
        self.max_position_size = config['max_position_size']
        
        logger.info(f"Modelo cargado desde {filepath}")
    
    def __del__(self):
        """Limpia recursos al destruir"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)

class LSTMModel(nn.Module):
    """Modelo LSTM para predicción de series temporales"""
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 2, dropout: float = 0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        
        # Activation and dropout
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Take last time step
        last_time_step = lstm_out[:, -1, :]
        
        # Fully connected layers
        out = self.fc1(last_time_step)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.fc3(out)
        
        return out

class TransformerModel(nn.Module):
    """Modelo Transformer para predicción de series temporales"""
    
    def __init__(self, input_size: int, d_model: int = 128,
                 nhead: int = 8, num_layers: int = 3, dropout: float = 0.1):
        super(TransformerModel, self).__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_projection = nn.Linear(d_model, 1)
        
    def forward(self, x):
        # Project input to d_model dimensions
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Take mean across sequence
        x = x.mean(dim=1)
        
        # Output projection
        return self.output_projection(x)

class PositionalEncoding(nn.Module):
    """Codificación posicional para Transformer"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class EnsembleMLStrategy(BaseStrategy):
    """Estrategia que combina múltiples modelos de ML"""
    
    def __init__(self, symbols: List[str], **kwargs):
        super().__init__("EnsembleML", symbols, **kwargs)
        
        # Modelos del ensemble
        self.model_configs = {
            'lgb': {'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.05},
            'xgb': {'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.05},
            'rf': {'n_estimators': 100, 'max_depth': 10},
            'gbr': {'n_estimators': 100, 'max_depth': 5},
            'nn': {'hidden_layer_sizes': (100, 50, 25), 'max_iter': 500}
        }
    
    def train_models(self, training_data: Dict[str, pd.DataFrame]):
        """Entrena ensemble de modelos para cada símbolo"""
        
        for symbol in self.symbols:
            if symbol not in training_data:
                continue
            
            logger.info(f"Entrenando ensemble para {symbol}...")
            
            # Preparar datos
            df = training_data[symbol]
            features = self.prepare_features(df)
            
            # Target: retorno del siguiente período
            target = df['log_returns'].shift(-1)
            
            # Eliminar NaN
            mask = ~(features.isna().any(axis=1) | target.isna())
            X = features[mask].values
            y = target[mask].values
            
            if len(X) < 100:
                logger.warning(f"Datos insuficientes para {symbol}")
                continue
            
            # Normalizar features
            scaler = RobustScaler()
            X_scaled = scaler.fit_transform(X)
            self.scalers[symbol] = scaler
            
            # Split temporal
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X_scaled[:split_idx], X_scaled[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Entrenar modelos
            models = {}
            
            # LightGBM
            lgb_model = lgb.LGBMRegressor(**self.model_configs['lgb'], n_jobs=-1)
            lgb_model.fit(X_train, y_train)
            models['lgb'] = lgb_model
            
            # XGBoost
            xgb_model = xgb.XGBRegressor(**self.model_configs['xgb'], n_jobs=-1)
            xgb_model.fit(X_train, y_train)
            models['xgb'] = xgb_model
            
            # Random Forest
            rf_model = RandomForestClassifier(**self.model_configs['rf'], n_jobs=-1)
            y_class = (y_train > 0).astype(int)
            rf_model.fit(X_train, y_class)
            models['rf'] = rf_model
            
            # Gradient Boosting
            gbr_model = GradientBoostingRegressor(**self.model_configs['gbr'])
            gbr_model.fit(X_train, y_train)
            models['gbr'] = gbr_model
            
            # Neural Network
            nn_model = MLPRegressor(**self.model_configs['nn'])
            nn_model.fit(X_train, y_train)
            models['nn'] = nn_model
            
            self.models[symbol] = models
            
            # Calcular importancia de features
            self.feature_importance[symbol] = {
                'lgb': dict(zip(features.columns, lgb_model.feature_importances_)),
                'xgb': dict(zip(features.columns, xgb_model.feature_importances_)),
                'rf': dict(zip(features.columns, rf_model.feature_importances_))
            }
            
            logger.info(f"✓ Ensemble entrenado para {symbol}")
    
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[TradingSignal]:
        """Genera señales usando el ensemble de modelos"""
        signals = []
        
        if self.use_parallel:
            # Generar señales en paralelo
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = []
                for symbol in self.symbols:
                    if symbol in data and symbol in self.models:
                        future = executor.submit(self._generate_signal_for_symbol, symbol, data[symbol])
                        futures.append(future)
                
                for future in as_completed(futures):
                    try:
                        signal = future.result()
                        if signal:
                            signals.append(signal)
                    except Exception as e:
                        logger.error(f"Error generando señal: {e}")
        else:
            # Generar señales secuencialmente
            for symbol in self.symbols:
                if symbol in data and symbol in self.models:
                    signal = self._generate_signal_for_symbol(symbol, data[symbol])
                    if signal:
                        signals.append(signal)
        
        return signals
    
    def _generate_signal_for_symbol(self, symbol: str, df: pd.DataFrame) -> Optional[TradingSignal]:
        """Genera señal para un símbolo específico"""
        
        # Preparar features
        features = self.prepare_features(df)
        if features.empty:
            return None
        
        # Última observación
        X = features.iloc[-1:].values
        
        if symbol not in self.scalers:
            return None
        
        X_scaled = self.scalers[symbol].transform(X)
        
        # Predicciones del ensemble
        predictions = {}
        confidences = {}
        
        models = self.models[symbol]
        
        # Regresores
        for name in ['lgb', 'xgb', 'gbr', 'nn']:
            if name in models:
                pred = models[name].predict(X_scaled)[0]
                predictions[name] = pred
                confidences[name] = min(abs(pred) * 10, 1.0)  # Confianza basada en magnitud
        
        # Clasificador
        if 'rf' in models:
            prob = models['rf'].predict_proba(X_scaled)[0]
            predictions['rf'] = prob[1] - 0.5  # Probabilidad de subida
            confidences['rf'] = abs(prob[1] - 0.5) * 2
        
        # Consenso del ensemble
        avg_prediction = np.mean(list(predictions.values()))
        avg_confidence = np.mean(list(confidences.values()))
        
        # Determinar tipo de señal
        if avg_prediction > 0.001:
            signal_type = SignalType.STRONG_LONG if avg_prediction > 0.003 else SignalType.LONG
        elif avg_prediction < -0.001:
            signal_type = SignalType.STRONG_SHORT if avg_prediction < -0.003 else SignalType.SHORT
        else:
            signal_type = SignalType.NEUTRAL
        
        # Determinar nivel de riesgo
        current_volatility = df['realized_vol_20'].iloc[-1] if 'realized_vol_20' in df.columns else 0.02
        
        if current_volatility > 0.3:
            risk_level = RiskLevel.EXTREME
        elif current_volatility > 0.2:
            risk_level = RiskLevel.HIGH
        elif current_volatility > 0.1:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW
        
        # Calcular stop loss y take profit
        atr = df['ATR_14'].iloc[-1] if 'ATR_14' in df.columns else df['close'].rolling(14).std().iloc[-1]
        
        if signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
            stop_loss = -atr * 2
            take_profit = atr * 3
        else:
            stop_loss = atr * 2
            take_profit = -atr * 3
        
        # Crear señal
        signal = TradingSignal(
            timestamp=datetime.now(),
            symbol=symbol,
            signal_type=signal_type,
            confidence=avg_confidence,
            predicted_return=avg_prediction,
            risk_level=risk_level,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=self.max_position_size,
            metadata={
                'predictions': predictions,
                'feature_importance': self.feature_importance.get(symbol, {}),
                'current_price': df['close'].iloc[-1]
            }
        )
        
        return signal if signal.confidence >= self.confidence_threshold else None

# Función de utilidad para crear estrategias
def create_strategy(strategy_type: str, symbols: List[str], **kwargs) -> BaseStrategy:
    """
    Factory para crear estrategias
    
    Args:
        strategy_type: Tipo de estrategia ('ensemble', 'lstm', 'mean_reversion', etc.)
        symbols: Lista de símbolos
        **kwargs: Parámetros adicionales
    
    Returns:
        Instancia de estrategia
    """
    strategies = {
        'ensemble': EnsembleMLStrategy,
        # Aquí se agregarán más estrategias
    }
    
    if strategy_type not in strategies:
        raise ValueError(f"Tipo de estrategia '{strategy_type}' no reconocido")
    
    return strategies[strategy_type](symbols, **kwargs)

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE ESTRATEGIAS ===")
    
    # Configuración de test
    test_symbols = ['AAPL', 'MSFT', 'GOOGL']
    
    # Crear estrategia ensemble
    strategy = create_strategy(
        'ensemble',
        test_symbols,
        lookback_period=252,
        confidence_threshold=0.6,
        use_ml=True,
        use_parallel=True
    )
    
    print(f"\n📊 Estrategia creada: {strategy.name}")
    print(f"Símbolos: {strategy.symbols}")
    print(f"Usando ML: {strategy.use_ml}")
    print(f"Procesamiento paralelo: {strategy.use_parallel}")
    print(f"Workers disponibles: {MAX_WORKERS}")
    
    # Generar datos de prueba
    np.random.seed(42)
    dates = pd.date_range('2022-01-01', periods=500, freq='D')
    
    test_data = {}
    for symbol in test_symbols:
        prices = 100 * np.exp(np.cumsum(np.random.randn(500) * 0.02))
        test_data[symbol] = pd.DataFrame({
            'open': prices * (1 + np.random.randn(500) * 0.01),
            'high': prices * (1 + np.abs(np.random.randn(500) * 0.02)),
            'low': prices * (1 - np.abs(np.random.randn(500) * 0.02)),
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, 500),
            'adjusted_close': prices
        }, index=dates)
        
        # Procesar datos
        test_data[symbol] = data_processor.process_price_data(test_data[symbol])
    
    print("\n🎓 Entrenando modelos...")
    strategy.train_models(test_data)
    
    print("\n📈 Generando señales...")
    signals = strategy.generate_signals(test_data)
    
    print(f"\n💡 Señales generadas: {len(signals)}")
    for signal in signals[:3]:  # Mostrar primeras 3 señales
        print(f"\n  Símbolo: {signal.symbol}")
        print(f"  Tipo: {signal.signal_type.name}")
        print(f"  Confianza: {signal.confidence:.2%}")
        print(f"  Retorno esperado: {signal.predicted_return:.4f}")
        print(f"  Nivel de riesgo: {signal.risk_level.name}")
    
    print("\n✅ Test completado exitosamente")
# Fichero: src/analysis/econophysics_helpers.py

import numpy as np
from numba import jit, prange
from typing import Tuple

@jit(nopython=True, parallel=True, cache=True)
def calculate_lyapunov_parallel(data: np.ndarray, m: int, tau: int, n_neighbors: int) -> np.ndarray:
    """
    Calcula exponente de Lyapunov usando paralelización.
    Mide la sensibilidad a condiciones iniciales (caos).
    """
    n = len(data)
    n_embed = n - (m - 1) * tau
    
    if n_embed <= 1:
        return np.array([0.0])
    
    embedded = np.zeros((n_embed, m))
    for i in prange(n_embed):
        for j in range(m):
            embedded[i, j] = data[i + j * tau]
    
    lyapunov_exp = np.zeros(n_embed - 1)
    
    for i in prange(n_embed - 1):
        distances = np.sqrt(np.sum((embedded[i] - embedded)**2, axis=1))
        
        sorted_indices = np.argsort(distances)
        
        div_sum = 0.0
        count = 0
        for j in range(1, min(n_neighbors + 1, n_embed)):
            neighbor_idx = sorted_indices[j]
            if neighbor_idx < n_embed - 1:
                initial_dist = distances[neighbor_idx]
                if initial_dist > 1e-10:
                    next_dist = np.sqrt(np.sum((embedded[i + 1] - embedded[neighbor_idx + 1])**2))
                    if next_dist > 1e-10:
                        div_sum += np.log(next_dist / initial_dist)
                        count += 1
        
        if count > 0:
            lyapunov_exp[i] = div_sum / count
            
    return lyapunov_exp

@jit(nopython=True, cache=True)
def calculate_correlation_dimension(data: np.ndarray, m: int, tau: int, r_values: np.ndarray) -> np.ndarray:
    """
    Calcula dimensión de correlación (medida de complejidad fractal).
    """
    n = len(data)
    n_embed = n - (m - 1) * tau
    
    if n_embed < 2:
        return np.zeros(len(r_values))

    embedded = np.zeros((n_embed, m))
    for i in range(n_embed):
        for j in range(m):
            embedded[i, j] = data[i + j * tau]
    
    correlation_sum = np.zeros(len(r_values))
    
    for r_idx, r in enumerate(r_values):
        count = 0
        for i in range(n_embed):
            for j in range(i + 1, n_embed):
                dist_sq = 0.0
                for k in range(m):
                    dist_sq += (embedded[i, k] - embedded[j, k]) ** 2
                
                if np.sqrt(dist_sq) < r:
                    count += 1
        
        correlation_sum[r_idx] = 2.0 * count / (n_embed * (n_embed - 1))
    
    return correlation_sum

@jit(nopython=True, parallel=True, cache=True)
def calculate_multifractal_spectrum(data: np.ndarray, q_values: np.ndarray, scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula espectro multifractal usando método de box-counting.
    """
    n = len(data)
    n_q = len(q_values)
    n_scales = len(scales)
    
    total_abs_sum = np.sum(np.abs(data))
    if total_abs_sum == 0:
        return np.zeros((n_q, n_scales)), np.zeros(n_q)

    tau = np.zeros((n_q, n_scales))
    
    for q_idx in prange(n_q):
        q = q_values[q_idx]
        
        for scale_idx in range(n_scales):
            scale = int(scales[scale_idx])
            n_boxes = n // scale
            
            if n_boxes < 2: continue
            
            partition_sum = 0.0
            
            for box in range(n_boxes):
                start = box * scale
                end = start + scale
                box_data = data[start:end]
                box_range = np.ptp(box_data)
                
                if box_range > 0:
                    p = box_range / total_abs_sum
                    if p > 1e-10:
                        if q == 1:
                            partition_sum += p * np.log(p)
                        else:
                            partition_sum += p ** q
            
            if q == 1:
                tau[q_idx, scale_idx] = partition_sum  # No se multiplica por -1 aquí, se hace al calcular Dq
            else:
                if partition_sum > 1e-10:
                    tau[q_idx, scale_idx] = np.log(partition_sum)
    
    D_q = np.zeros(n_q)
    log_scales = np.log(scales)
    for q_idx in range(n_q):
        q = q_values[q_idx]
        valid_idx = tau[q_idx, :] != 0
        if np.sum(valid_idx) > 2:
            y = tau[q_idx, valid_idx]
            x = log_scales[valid_idx]
            slope = np.polyfit(x, y, 1)[0]
            
            if q == 1:
                D_q[q_idx] = slope
            else:
                D_q[q_idx] = slope / (q - 1)

    return tau, D_q
# src/analysis/network.py
"""
Sistema de análisis de redes financieras con visualización interactiva
Detecta clusters, comunidades y activos influyentes usando paralelización masiva
"""

import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from functools import lru_cache
import warnings

# Visualización
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

# Análisis de redes
from scipy import stats, sparse
from scipy.spatial.distance import pdist, squareform
from scipy.cluster import hierarchy
from sklearn.cluster import SpectralClustering, DBSCAN, AgglomerativeClustering
from sklearn.covariance import GraphicalLassoCV, LedoitWolf
from sklearn.manifold import TSNE, MDS
from sklearn.decomposition import PCA
import community as community_louvain  # python-louvain
from scipy.stats import entropy
import numba
from numba import jit, prange

# Importar configuración
from src.core.config_manager import config_manager, data_cache, shared_process_pool

# Configuración
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# Funciones optimizadas con Numba
@jit(nopython=True, parallel=True, cache=True)
def calculate_correlation_matrix_parallel(returns: np.ndarray) -> np.ndarray:
    """Calcula matriz de correlación usando paralelización de Numba"""
    n_assets = returns.shape[1]
    corr_matrix = np.zeros((n_assets, n_assets))
    
    for i in prange(n_assets):
        for j in range(i, n_assets):
            if i == j:
                corr_matrix[i, j] = 1.0
            else:
                # Correlación de Pearson
                mean_i = np.mean(returns[:, i])
                mean_j = np.mean(returns[:, j])
                
                numerator = 0.0
                denom_i = 0.0
                denom_j = 0.0
                
                for k in range(len(returns)):
                    diff_i = returns[k, i] - mean_i
                    diff_j = returns[k, j] - mean_j
                    numerator += diff_i * diff_j
                    denom_i += diff_i ** 2
                    denom_j += diff_j ** 2
                
                if denom_i > 0 and denom_j > 0:
                    correlation = numerator / np.sqrt(denom_i * denom_j)
                    corr_matrix[i, j] = correlation
                    corr_matrix[j, i] = correlation
                else:
                    corr_matrix[i, j] = 0.0
                    corr_matrix[j, i] = 0.0
    
    return corr_matrix

@jit(nopython=True, cache=True)
def calculate_distance_matrix(corr_matrix: np.ndarray) -> np.ndarray:
    """Convierte correlación a distancia para clustering"""
    return np.sqrt(2 * (1 - np.abs(corr_matrix)))

class NetworkBuilder:
    """Construcción y análisis de redes financieras"""
    
    def __init__(self):
        self.cache = data_cache
        logger.info(f"NetworkBuilder inicializado")
    
    def build_correlation_network(self, returns_df: pd.DataFrame,
                                 method: str = 'pearson',
                                 threshold: float = 0.3) -> nx.Graph:
        """
        Construye red de correlaciones entre activos
        
        Args:
            returns_df: DataFrame con retornos de múltiples activos
            method: Método de correlación ('pearson', 'spearman', 'kendall')
            threshold: Umbral mínimo de correlación para crear arista
        """
        # Calcular matriz de correlación
        if method == 'pearson' and len(returns_df) > 1000:
            # Usar versión paralela para datasets grandes
            corr_matrix = calculate_correlation_matrix_parallel(returns_df.values)
            corr_df = pd.DataFrame(corr_matrix, 
                                  index=returns_df.columns,
                                  columns=returns_df.columns)
        else:
            corr_df = returns_df.corr(method=method)
        
        # Crear grafo
        G = nx.Graph()
        
        # Agregar nodos
        for asset in returns_df.columns:
            G.add_node(asset, 
                      returns_mean=returns_df[asset].mean(),
                      returns_std=returns_df[asset].std(),
                      sharpe=returns_df[asset].mean() / returns_df[asset].std() if returns_df[asset].std() != 0 else 0)
        
        # Agregar aristas (solo correlaciones significativas)
        for i in range(len(corr_df.columns)):
            for j in range(i+1, len(corr_df.columns)):
                corr_value = corr_df.iloc[i, j]
                if abs(corr_value) > threshold:
                    G.add_edge(corr_df.columns[i], 
                             corr_df.columns[j],
                             weight=abs(corr_value),
                             correlation=corr_value)
        
        logger.info(f"Red construida: {G.number_of_nodes()} nodos, {G.number_of_edges()} aristas")
        return G
    
    def build_minimum_spanning_tree(self, returns_df: pd.DataFrame) -> nx.Graph:
        """
        Construye Minimum Spanning Tree (MST) de la red
        Útil para identificar la estructura jerárquica del mercado
        """
        # <-- FIX 1 (Recomendado): Limpiar columnas con todos los valores nulos
        returns_df = returns_df.dropna(axis=1, how='all')
        
        # Calcular matriz de correlación
        corr_matrix = returns_df.corr()
        
        # Convertir a distancia
        distance_matrix = np.sqrt(2 * (1 - corr_matrix))
        
        # Crear grafo completo con distancias
        G = nx.Graph()
        assets = list(returns_df.columns)
        
        for i, asset1 in enumerate(assets):
            for j, asset2 in enumerate(assets):
                if i < j:
                    # Añadir arista solo si la distancia es un número válido
                    dist = distance_matrix.iloc[i, j]
                    if not np.isnan(dist):
                        G.add_edge(asset1, asset2, weight=dist)
        
        # Calcular MST
        mst = nx.minimum_spanning_tree(G)
        
        # Agregar atributos a nodos
        # <-- FIX 2 (Principal): Iterar sobre los nodos del MST, no sobre la lista original de assets
        for asset in mst.nodes():
            mst.nodes[asset]['degree'] = mst.degree(asset)
            # Asegurarse de que el asset existe en returns_df antes de acceder a él
            if asset in returns_df.columns:
                mst.nodes[asset]['returns_mean'] = returns_df[asset].mean()
                mst.nodes[asset]['returns_std'] = returns_df[asset].std()
        
        return mst
    
    def build_planar_maximally_filtered_graph(self, returns_df: pd.DataFrame) -> nx.Graph:
        """
        Construye Planar Maximally Filtered Graph (PMFG)
        Preserva más información que MST manteniendo propiedades planares
        """
        corr_matrix = returns_df.corr()
        distance_matrix = np.sqrt(2 * (1 - corr_matrix))
        
        # Crear lista de todas las aristas posibles ordenadas por distancia
        edges = []
        assets = list(returns_df.columns)
        
        for i in range(len(assets)):
            for j in range(i+1, len(assets)):
                edges.append((distance_matrix.iloc[i, j], assets[i], assets[j]))
        
        edges.sort()
        
        # Construir PMFG agregando aristas mientras se mantenga planar
        pmfg = nx.Graph()
        pmfg.add_nodes_from(assets)
        
        for distance, u, v in edges:
            pmfg.add_edge(u, v, weight=1/distance if distance > 0 else 1)
            
            # Verificar si sigue siendo planar
            if not nx.check_planarity(pmfg)[0]:
                pmfg.remove_edge(u, v)
            
            # PMFG tiene máximo 3(N-2) aristas
            if pmfg.number_of_edges() >= 3 * (len(assets) - 2):
                break
        
        return pmfg

class NetworkMetrics:
    """Cálculo de métricas de red con paralelización"""
    
    def __init__(self):
        self.cache = data_cache
        logger.info("NetworkMetrics inicializado")
    
    def calculate_centrality_measures(self, G: nx.Graph, 
                                     parallel: bool = True) -> pd.DataFrame:
        """
        Calcula múltiples medidas de centralidad en paralelo
        
        Returns:
            DataFrame con todas las métricas de centralidad
        """
        if parallel and G.number_of_nodes() > 20:
            return self._calculate_centrality_parallel(G)
        else:
            return self._calculate_centrality_sequential(G)
    
    def _calculate_centrality_sequential(self, G: nx.Graph) -> pd.DataFrame:
        """Calcula centralidades de forma secuencial"""
        metrics = {}
        
        # Degree Centrality
        metrics['degree'] = nx.degree_centrality(G)
        
        # Betweenness Centrality
        metrics['betweenness'] = nx.betweenness_centrality(G, weight='weight')
        
        # Closeness Centrality
        metrics['closeness'] = nx.closeness_centrality(G, distance='weight')
        
        # Eigenvector Centrality
        try:
            metrics['eigenvector'] = nx.eigenvector_centrality(G, weight='weight', max_iter=1000)
        except:
            metrics['eigenvector'] = {node: 0 for node in G.nodes()}
        
        # PageRank
        metrics['pagerank'] = nx.pagerank(G, weight='weight')
        
        # Clustering Coefficient
        metrics['clustering'] = nx.clustering(G, weight='weight')
        
        # Crear DataFrame
        df = pd.DataFrame(metrics)
        
        # Agregar métricas adicionales
        df['weighted_degree'] = pd.Series(dict(G.degree(weight='weight')))
        
        return df
    
    def _calculate_centrality_parallel(self, G: nx.Graph) -> pd.DataFrame:
        """Calcula centralidades usando paralelización"""
        centrality_functions = {
            'degree': nx.degree_centrality,
            'betweenness': lambda g: nx.betweenness_centrality(g, weight='weight'),
            'closeness': lambda g: nx.closeness_centrality(g, distance='weight'),
            'eigenvector': lambda g: self._safe_eigenvector_centrality(g),
            'pagerank': lambda g: nx.pagerank(g, weight='weight'),
            'clustering': lambda g: nx.clustering(g, weight='weight')
        }
        
        results = {}
        
        with ProcessPoolExecutor(max_workers=len(centrality_functions)) as executor:
            futures = {}
            
            for name, func in centrality_functions.items():
                future = executor.submit(func, G)
                futures[future] = name
            
            for future in as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result(timeout=30)
                    logger.info(f"✓ Centralidad {name} calculada")
                except Exception as e:
                    logger.error(f"✗ Error calculando {name}: {e}")
                    results[name] = {node: 0 for node in G.nodes()}
        
        df = pd.DataFrame(results)
        df['weighted_degree'] = pd.Series(dict(G.degree(weight='weight')))
        
        return df
    
    @staticmethod
    def _safe_eigenvector_centrality(G):
        """Wrapper seguro para eigenvector centrality"""
        try:
            return nx.eigenvector_centrality(G, weight='weight', max_iter=1000)
        except:
            return {node: 0 for node in G.nodes()}
    
    def identify_influential_nodes(self, centrality_df: pd.DataFrame,
                                   top_n: int = 10) -> Dict[str, List[str]]:
        """
        Identifica los nodos más influyentes según diferentes métricas
        
        Args:
            centrality_df: DataFrame con métricas de centralidad
            top_n: Número de nodos top a retornar
        """
        influential = {}
        
        for metric in centrality_df.columns:
            top_nodes = centrality_df.nlargest(top_n, metric).index.tolist()
            influential[f'top_{metric}'] = top_nodes
        
        # Calcular score compuesto
        # Normalizar cada métrica a [0, 1]
        normalized = (centrality_df - centrality_df.min()) / (centrality_df.max() - centrality_df.min())
        composite_score = normalized.mean(axis=1)
        
        influential['composite'] = composite_score.nlargest(top_n).index.tolist()
        influential['composite_scores'] = composite_score.nlargest(top_n).to_dict()
        
        return influential

class CommunityDetection:
    """Detección de comunidades y clusters en la red"""

    def __init__(self):
        self.cache = data_cache
        self.executor = shared_process_pool
        logger.info(f"CommunityDetection inicializado")

    # FIX: Pasa el executor como argumento en lugar de usar self.executor
    def detect_communities_ensemble(self, G: nx.Graph, executor: ProcessPoolExecutor) -> Dict[str, Any]:
        """Detecta comunidades usando múltiples algoritmos en paralelo"""
        algorithms = {
            'louvain': self._louvain_communities,
            'label_propagation': self._label_propagation,
            'greedy_modularity': self._greedy_modularity,
            'spectral': self._spectral_clustering
        }
        
        results = {}
        futures = {}
        for name, func in algorithms.items():
            future = executor.submit(func, G)
            futures[future] = name
        
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result(timeout=30)
            except Exception as e:
                logger.error(f"✗ Error en {name}: {e}")
        
        if results:
            # FIX: Asegúrate de que los resultados son válidos antes de calcular el consenso
            valid_partitions = {k: v for k, v in results.items() if isinstance(v, dict) and v}
            if valid_partitions:
                results['consensus'] = self._consensus_communities(valid_partitions)
        
        return results

    @staticmethod
    def _louvain_communities(G: nx.Graph) -> Dict[str, int]:
        """Algoritmo de Louvain para detección de comunidades"""
        return community_louvain.best_partition(G, weight='weight')

    @staticmethod
    def _label_propagation(G: nx.Graph) -> Dict[str, int]:
        """Label Propagation Algorithm"""
        communities = nx.algorithms.community.label_propagation_communities(G)
        partition = {node: i for i, comm in enumerate(communities) for node in comm}
        return partition

    @staticmethod
    def _greedy_modularity(G: nx.Graph) -> Dict[str, int]:
        """Greedy Modularity Communities"""
        communities = nx.algorithms.community.greedy_modularity_communities(G, weight='weight')
        partition = {node: i for i, comm in enumerate(communities) for node in comm}
        return partition

    @staticmethod
    def _spectral_clustering(G: nx.Graph, n_clusters: int = None) -> Dict[str, int]:
        """Spectral Clustering"""
        adj_matrix = nx.to_numpy_array(G, weight='weight')
        if n_clusters is None:
            n_clusters = min(5, G.number_of_nodes() // 10)
        
        if G.number_of_nodes() < 2: return {node: 0 for node in G.nodes()}

        spectral = SpectralClustering(
            n_clusters=max(1, n_clusters),
            affinity='precomputed',
            random_state=42
        )
        labels = spectral.fit_predict(adj_matrix)
        nodes = list(G.nodes())
        return {nodes[i]: labels[i] for i in range(len(nodes))}

    @staticmethod
    def _consensus_communities(results: Dict[str, Dict]) -> Dict[str, int]:
        """Calcula comunidades consenso a partir de múltiples métodos"""
        if not results:
            return {}
        
        all_nodes = set()
        valid_partitions = [p for p in results.values() if isinstance(p, dict)]
        if not valid_partitions: return {}
        
        for partition in valid_partitions:
            all_nodes.update(partition.keys())
        
        n_nodes = len(all_nodes)
        
        # <-- FIX PRINCIPAL: Añadir guarda para n_nodes < 2
        if n_nodes < 2:
            return {node: 0 for node in all_nodes}
            
        node_list = list(all_nodes)
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        co_occurrence = np.zeros((n_nodes, n_nodes))
        
        for partition in valid_partitions:
            for i in range(n_nodes):
                for j in range(i, n_nodes):
                    node1, node2 = node_list[i], node_list[j]
                    if node1 in partition and node2 in partition and partition[node1] == partition[node2]:
                        co_occurrence[i, j] += 1
                        co_occurrence[j, i] += 1
        
        co_occurrence /= len(valid_partitions)
        
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.5,
            metric='precomputed',  # <-- FIX: 'affinity' es para datos, 'metric' para matrices de distancia
            linkage='average'
        )
        
        distance_matrix = 1 - co_occurrence
        np.fill_diagonal(distance_matrix, 0) # Asegurar diagonal de ceros
        
        labels = clustering.fit_predict(np.nan_to_num(distance_matrix)) # <-- FIX: Limpiar NaNs
        
        return {node_list[i]: labels[i] for i in range(n_nodes)}
        
        # Normalizar
        co_occurrence /= len(results) if len(results) > 0 else 1
        
        # Aplicar clustering jerárquico a la matriz de co-ocurrencia
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.5,
            metric='precomputed',  # <-- ponia affinity
            linkage='average'
        )
        
        distance_matrix = 1 - co_occurrence
        # Ensure the distance matrix is valid
        distance_matrix = np.nan_to_num(distance_matrix)
        np.fill_diagonal(distance_matrix, 0)
        
        labels = clustering.fit_predict(distance_matrix)
        
        # Convertir a diccionario
        consensus = {node_list[i]: labels[i] for i in range(n_nodes)}
        
        return consensus
    
    
    def calculate_modularity(self, G: nx.Graph, partition: Dict[str, int]) -> float:
        """Calcula la modularidad de una partición"""


# <-- FIX: Añadir esta comprobación para grafos sin aristas
        if G.number_of_edges() == 0:
            return 0.0  # La modularidad es 0 si no hay conexiones

        communities = {}
        for node, comm_id in partition.items():
            if comm_id not in communities:
                communities[comm_id] = set()
            communities[comm_id].add(node)

        return nx.algorithms.community.modularity(G, list(communities.values()), weight='weight')
        
class NetworkVisualization:
    """Visualización interactiva de redes financieras"""
    
    def __init__(self):
        self.cache = data_cache
        self.executor = shared_process_pool
        logger.info("NetworkVisualization inicializado")
    
    def plot_interactive_network(self, G: nx.Graph,
                                centrality_df: pd.DataFrame = None,
                                communities: Dict[str, int] = None,
                                title: str = "Financial Network") -> go.Figure:
        """
        Crea visualización interactiva de la red con Plotly
        
        Args:
            G: Grafo de NetworkX
            centrality_df: DataFrame con métricas de centralidad
            communities: Diccionario de asignación de comunidades
            title: Título del gráfico
        """
        # Calcular layout
        pos = self._calculate_layout(G)
        
        # Preparar datos de aristas
        edge_x = []
        edge_y = []
        edge_weights = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_weights.append(G[edge[0]][edge[1]].get('weight', 0.5))
        
        # Crear trazas de aristas
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color='rgba(125,125,125,0.5)'),
            hoverinfo='none',
            mode='lines',
            name='Connections'
        )
        
        # Preparar datos de nodos
        node_x = []
        node_y = []
        node_text = []
        node_color = []
        node_size = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            # Texto hover
            text = f"<b>{node}</b><br>"
            if centrality_df is not None and node in centrality_df.index:
                text += f"Degree: {centrality_df.loc[node, 'degree']:.3f}<br>"
                text += f"Betweenness: {centrality_df.loc[node, 'betweenness']:.3f}<br>"
                text += f"PageRank: {centrality_df.loc[node, 'pagerank']:.3f}"
                
                # Tamaño basado en PageRank
                node_size.append(20 + 50 * centrality_df.loc[node, 'pagerank'])
            else:
                node_size.append(15)
            
            node_text.append(text)
            
            # Color basado en comunidad
            if communities and node in communities:
                node_color.append(communities[node])
            else:
                node_color.append(0)
        
        # Crear traza de nodos
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            text=[node for node in G.nodes()],
            textposition="top center",
            hovertext=node_text,
            marker=dict(
                showscale=True,
                colorscale='Viridis',
                color=node_color,
                size=node_size,
                colorbar=dict(
                    thickness=15,
                    title="Community",
                    xanchor="left"
                    ),
                line_width=2
            ),
            name='Assets'
        )
        
        # Crear figura
        fig = go.Figure(data=[edge_trace, node_trace])
        
        # Actualizar layout
        fig.update_layout(
            title=title,
            titlefont_size=16,
            showlegend=True,
            hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            height=800
        )
        
        return fig
    
    def _calculate_layout(self, G: nx.Graph, layout_type: str = 'spring') -> Dict:
        """Calcula el layout óptimo para la red"""
        if layout_type == 'spring':
            return nx.spring_layout(G, k=1/np.sqrt(G.number_of_nodes()), iterations=50)
        elif layout_type == 'kamada_kawai':
            return nx.kamada_kawai_layout(G)
        elif layout_type == 'circular':
            return nx.circular_layout(G)
        else:
            return nx.spring_layout(G)
    
    def plot_correlation_heatmap(self, corr_matrix: pd.DataFrame,
                                title: str = "Correlation Matrix") -> go.Figure:
        """Crea heatmap interactivo de correlaciones"""
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 10},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Assets",
            yaxis_title="Assets",
            height=600,
            width=800
        )
        
        return fig
    
    def plot_hierarchical_clustering(self, returns_df: pd.DataFrame,
                                    method: str = 'ward') -> go.Figure:
        """Crea dendrograma interactivo de clustering jerárquico"""
        # Calcular matriz de distancia
        corr_matrix = returns_df.corr()
        distance_matrix = np.sqrt(2 * (1 - corr_matrix))
        
        # Clustering jerárquico
        condensed_distance = squareform(distance_matrix)
        linkage_matrix = hierarchy.linkage(condensed_distance, method=method)
        
        # Crear dendrograma con Plotly
        fig = go.Figure()
        
        dendro = hierarchy.dendrogram(
            linkage_matrix,
            labels=list(returns_df.columns),
            no_plot=True
        )
        
        # Convertir a formato Plotly
        for i, (x, y) in enumerate(zip(dendro['icoord'], dendro['dcoord'])):
            fig.add_trace(go.Scatter(
                x=x, y=y,
                mode='lines',
                line=dict(color='black', width=1),
                showlegend=False,
                hoverinfo='skip'
            ))
        
        # Agregar etiquetas
        fig.add_trace(go.Scatter(
            x=[x for x in range(5, len(dendro['ivl']) * 10 + 5, 10)],
            y=[0] * len(dendro['ivl']),
            mode='text',
            text=dendro['ivl'],
            textposition='bottom center',
            showlegend=False
        ))
        
        fig.update_layout(
            title="Hierarchical Clustering Dendrogram",
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(title="Distance"),
            height=600,
            width=1000
        )
        
        return fig
    
    def plot_network_evolution(self, returns_dict: Dict[str, pd.DataFrame],
                              window_size: int = 60,
                              step_size: int = 20) -> go.Figure:
        """
        Visualiza la evolución de la red a través del tiempo
        
        Args:
            returns_dict: Diccionario con retornos por período
            window_size: Tamaño de ventana para análisis
            step_size: Paso entre ventanas
        """
        # Combinar todos los retornos
        all_returns = pd.DataFrame(returns_dict)
        
        # Calcular métricas por ventana
        evolution_metrics = []
        dates = []
        
        for i in range(0, len(all_returns) - window_size, step_size):
            window = all_returns.iloc[i:i+window_size]
            
            # Construir red para esta ventana
            corr = window.corr()
            threshold = 0.3
            
            # Crear grafo temporal
            G_temp = nx.Graph()
            for col1 in corr.columns:
                for col2 in corr.columns:
                    if col1 != col2 and abs(corr.loc[col1, col2]) > threshold:
                        G_temp.add_edge(col1, col2, weight=abs(corr.loc[col1, col2]))
            
            # Calcular métricas
            if G_temp.number_of_nodes() > 0:
                metrics = {
                    'date': all_returns.index[i + window_size // 2],
                    'density': nx.density(G_temp),
                    'avg_clustering': nx.average_clustering(G_temp, weight='weight'),
                    'avg_degree': np.mean([d for n, d in G_temp.degree()]),
                    'n_components': nx.number_connected_components(G_temp)
                }
                evolution_metrics.append(metrics)
        
        # Crear DataFrame con métricas
        evolution_df = pd.DataFrame(evolution_metrics)
        
        # Crear figura con subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Network Density', 'Average Clustering',
                          'Average Degree', 'Connected Components')
        )
        
        # Agregar trazas
        fig.add_trace(
            go.Scatter(x=evolution_df['date'], y=evolution_df['density'],
                      mode='lines+markers', name='Density'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=evolution_df['date'], y=evolution_df['avg_clustering'],
                      mode='lines+markers', name='Clustering'),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(x=evolution_df['date'], y=evolution_df['avg_degree'],
                      mode='lines+markers', name='Avg Degree'),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=evolution_df['date'], y=evolution_df['n_components'],
                      mode='lines+markers', name='Components'),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Network Evolution Over Time",
            showlegend=False,
            height=800
        )
        
        return fig

class NetworkAnalysis:
    """Clase principal que orquesta todo el análisis de redes"""
    
    def __init__(self):
        self.builder = NetworkBuilder()
        self.metrics = NetworkMetrics()
        self.communities = CommunityDetection()
        self.visualization = NetworkVisualization()
        self.cache = data_cache
        self.executor = shared_process_pool
        logger.info("NetworkAnalysis inicializado con pool de workers compartido.")
    
    def analyze_portfolio_network(self, returns_df: pd.DataFrame,
                                 correlation_threshold: float = 0.3) -> Dict[str, Any]:
        """
        Análisis completo de la red del portfolio
        
        Args:
            returns_df: DataFrame con retornos de múltiples activos
            correlation_threshold: Umbral para crear aristas
        """
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'network_stats': {},
            'centrality': {},
            'communities': {},
            'influential_assets': {},
            'risk_contribution': {}
        }
        
        # Construir red de correlación
        logger.info("Construyendo red de correlaciones...")
        G = self.builder.build_correlation_network(
            returns_df, 
            threshold=correlation_threshold
        )
        
        # Estadísticas básicas de la red
        results['network_stats'] = {
            'n_nodes': G.number_of_nodes(),
            'n_edges': G.number_of_edges(),
            'density': nx.density(G),
            'avg_degree': np.mean([d for n, d in G.degree()]),
            'avg_clustering': nx.average_clustering(G, weight='weight'),
            'is_connected': nx.is_connected(G),
            'n_components': nx.number_connected_components(G),
            'diameter': nx.diameter(G) if nx.is_connected(G) else -1,
            'avg_path_length': nx.average_shortest_path_length(G) if nx.is_connected(G) else -1
        }
        
        # Calcular centralidades
        logger.info("Calculando métricas de centralidad...")
        centrality_df = self.metrics.calculate_centrality_measures(G, parallel=True)
        results['centrality'] = centrality_df.to_dict()
        
        # Identificar activos influyentes
        results['influential_assets'] = self.metrics.identify_influential_nodes(
            centrality_df, top_n=5
        )
        
        # Detectar comunidades
        logger.info("Detectando comunidades...")
        communities = self.communities.detect_communities_ensemble(G, self.executor)
        
        if communities:
            # Usar comunidades de consenso si están disponibles
            partition = communities.get('consensus', communities.get('louvain', {}))
            
            results['communities'] = {
                'partition': partition,
                'n_communities': len(set(partition.values())),
                'modularity': self.communities.calculate_modularity(G, partition)
            }
        
        # Construir MST y PMFG
        logger.info("Construyendo estructuras jerárquicas...")
        mst = self.builder.build_minimum_spanning_tree(returns_df)
        results['mst'] = {
            'n_edges': mst.number_of_edges(),
            # <-- FIX: Añadir una comprobación para manejar grafos MST vacíos
            'central_node': max(dict(mst.degree()).items(), key=lambda x: x[1])[0] if mst.number_of_nodes() > 0 else 'N/A'
        }
        
        # Análisis de riesgo sistémico
        results['systemic_risk'] = self._calculate_systemic_risk(G, centrality_df)
        
        # Guardar en caché
        cache_key = f"network_analysis_{datetime.now():%Y%m%d_%H%M}"
        self.cache.cache_analysis(cache_key, results, expiry_hours=24)
        
        return results
    
    def _calculate_systemic_risk(self, G: nx.Graph, 
                                centrality_df: pd.DataFrame) -> Dict[str, float]:
        """Calcula métricas de riesgo sistémico basadas en la red"""
        
        # Concentración de la red (basada en eigenvector centrality)
        eigenvector = centrality_df['eigenvector'].values
        concentration = np.sum(eigenvector ** 2)  # Herfindahl index
        
        # Vulnerabilidad (qué tan críticos son los nodos centrales)
        top_nodes = centrality_df.nlargest(3, 'eigenvector').index
        vulnerability = 0
        
        for node in top_nodes:
            # Simular remoción del nodo
            G_temp = G.copy()
            G_temp.remove_node(node)
            
            # Medir impacto
            if G_temp.number_of_nodes() > 0:
                new_components = nx.number_connected_components(G_temp)
                vulnerability += new_components / G.number_of_nodes()
        
        vulnerability /= len(top_nodes)
        
        # Densidad de conexiones (proxy para contagio)
        density = nx.density(G)
        
        # Score de riesgo sistémico compuesto
        systemic_risk_score = (concentration * 0.3 + 
                              vulnerability * 0.4 + 
                              density * 0.3)
        
        return {
            'concentration': concentration,
            'vulnerability': vulnerability,
            'connectivity': density,
            'systemic_risk_score': systemic_risk_score,
            'risk_level': 'HIGH' if systemic_risk_score > 0.7 else 
                         'MEDIUM' if systemic_risk_score > 0.4 else 'LOW'
        }
    
    def generate_network_report(self, returns_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Genera reporte completo con análisis y visualizaciones
        
        Returns:
            Diccionario con análisis y figuras de Plotly
        """
        # Análisis completo
        analysis = self.analyze_portfolio_network(returns_df)
        
        # Crear visualizaciones
        G = self.builder.build_correlation_network(returns_df)
        centrality_df = pd.DataFrame(analysis['centrality'])
        communities = analysis['communities'].get('partition', {})
        
        figures = {
            'network': self.visualization.plot_interactive_network(
                G, centrality_df, communities
            ),
            'correlation_heatmap': self.visualization.plot_correlation_heatmap(
                returns_df.corr()
            ),
            'dendrogram': self.visualization.plot_hierarchical_clustering(
                returns_df
            )
        }
        
        # Si hay suficientes datos, agregar evolución temporal
        if len(returns_df) > 100:
            figures['evolution'] = self.visualization.plot_network_evolution(
                returns_df.to_dict('series')
            )
        
        return {
            'analysis': analysis,
            'figures': figures
        }
    
    def __del__(self):
        """Limpia recursos al destruir"""
        if hasattr(self.builder, 'executor'):
            self.builder.executor.shutdown(wait=False)
        if hasattr(self.communities, 'executor'):
            self.communities.executor.shutdown(wait=False)


# Instancia singleton global
network_analysis = NetworkAnalysis()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE ANÁLISIS DE REDES ===")
    
    # Generar datos de prueba
    np.random.seed(42)
    n_assets = 20
    n_periods = 500
    
    # Simular retornos correlacionados
    mean_returns = np.random.randn(n_assets) * 0.001
    cov_matrix = np.random.randn(n_assets, n_assets) * 0.01
    cov_matrix = cov_matrix @ cov_matrix.T  # Hacer positiva definida
    
    returns = np.random.multivariate_normal(mean_returns, cov_matrix, n_periods)
    
    # Crear DataFrame
    asset_names = [f"ASSET_{i}" for i in range(n_assets)]
    returns_df = pd.DataFrame(returns, columns=asset_names)
    
    print(f"\n📊 Datos de prueba: {returns_df.shape}")
    
    # Ejecutar análisis
    print("\n🔍 Ejecutando análisis de red...")
    results = network_analysis.analyze_portfolio_network(returns_df)
    
    print("\n📈 Estadísticas de la Red:")
    for metric, value in results['network_stats'].items():
        print(f"  {metric}: {value}")
    
    print("\n🏆 Top 5 Activos Influyentes (PageRank):")
    influential = results['influential_assets'].get('composite', [])
    for i, asset in enumerate(influential[:5], 1):
        print(f"  {i}. {asset}")
    
    print("\n🎯 Riesgo Sistémico:")
    for metric, value in results['systemic_risk'].items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.3f}")
        else:
            print(f"  {metric}: {value}")
    
    print("\n✅ Análisis completado exitosamente")
# src/analysis/statistical.py
"""
Sistema de análisis estadístico y econométrico avanzado
Implementa GARCH, modelos de volatilidad, cointegración y más
Utiliza paralelización masiva para cálculos intensivos
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from functools import lru_cache
import warnings
from statsmodels.stats.diagnostic import acorr_ljungbox

# Modelos econométricos
from arch.univariate import GARCH, EGARCH, HARCH, ConstantMean, ZeroMean
from arch import arch_model

import multiprocessing as mp

# Definir el número de núcleos disponibles
NUM_CORES = mp.cpu_count()


# Función para crear un modelo GJR-GARCH
def create_gjr_model(returns, p=1, o=1, q=1):
    """
    Crea un modelo GJR-GARCH correctamente
    o=1 hace que sea GJR (términos asimétricos)
    """
    return arch_model(returns, vol='GARCH', p=p, o=o, q=q, dist='normal')




from statsmodels.tsa.stattools import coint, adfuller, grangercausalitytests
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.api import VAR, ARIMA
from scipy import stats, optimize
from scipy.stats import jarque_bera, normaltest
import ruptures as rpt  # Para detección de puntos de cambio
from hurst import compute_Hc  # Exponente de Hurst
import numba
from numba import jit, prange
from sklearn.mixture import GaussianMixture

# Importar configuración
from src.core.config_manager import config_manager, data_cache, shared_process_pool

# Configuración
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')



# Funciones optimizadas con Numba
@jit(nopython=True, parallel=True, cache=True)
def calculate_rolling_volatility(returns: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Calcula volatilidad para múltiples ventanas en paralelo"""
    n_returns = len(returns)
    n_windows = len(windows)
    volatilities = np.zeros((n_returns, n_windows))
    
    for w_idx in prange(n_windows):
        window = windows[w_idx]
        for i in range(window-1, n_returns):
            window_returns = returns[i-window+1:i+1]
            volatilities[i, w_idx] = np.std(window_returns) * np.sqrt(252)
    
    return volatilities

@jit(nopython=True, cache=True)
def calculate_realized_variance(high: np.ndarray, low: np.ndarray, 
                               close: np.ndarray, open_: np.ndarray) -> np.ndarray:
    """Calcula varianza realizada usando método Parkinson"""
    n = len(high)
    rv = np.zeros(n)
    
    for i in range(1, n):
        # Parkinson volatility estimator
        hl_component = (np.log(high[i] / low[i])) ** 2
        co_component = (np.log(close[i] / open_[i])) ** 2
        rv[i] = 0.5 * hl_component - (2 * np.log(2) - 1) * co_component
    
    return rv * 252  # Anualizar

class VolatilityModels:
    """Modelos de volatilidad con procesamiento paralelo"""
    
    def __init__(self):
        self.cache = data_cache
        self.executor = shared_process_pool
        logger.info(f"VolatilityModels inicializado y usando pool de workers compartido.")
    
    def fit_garch_family(self, returns: pd.Series, 
                         models: List[str] = None) -> Dict[str, Any]:
        """
        Ajusta múltiples modelos GARCH en paralelo
        
        Args:
            returns: Serie de retornos
            models: Lista de modelos a ajustar ['GARCH', 'EGARCH', 'GJR', 'HARCH']
        """
        if models is None:
            models = ['GARCH', 'EGARCH', 'GJR', 'HARCH']
        
        # Limpiar datos
        clean_returns = returns.dropna()
        if len(clean_returns) < 100:
            logger.warning("Insuficientes datos para modelos GARCH")
            return {}
        
        # Escalar retornos para mejor convergencia
        scaled_returns = clean_returns * 100
        
        # Ajustar modelos en paralelo
        futures = {}
        for model_type in models:
            future = self.executor.submit(
                self._fit_single_garch,
                scaled_returns,
                model_type
            )
            futures[future] = model_type
        
        # Recolectar resultados
        results = {}
        for future in as_completed(futures):
            model_type = futures[future]
            try:
                result = future.result(timeout=30)
                if result:
                    results[model_type] = result
                    logger.info(f"✓ {model_type} ajustado exitosamente")
            except Exception as e:
                logger.error(f"✗ Error ajustando {model_type}: {e}")
        
        # Seleccionar mejor modelo por AIC
        if results:
            best_model = min(results.items(), key=lambda x: x[1]['aic'])
            results['best_model'] = best_model[0]
            results['best_params'] = best_model[1]
        
        return results
    
    def _fit_single_garch(self, returns: pd.Series, model_type: str) -> Dict[str, Any]:
        """Ajusta un modelo GARCH individual"""
        try:
            # Configurar modelo según tipo
            if model_type == 'GARCH':
                model = arch_model(returns, vol='Garch', p=1, q=1, mean='Constant')
            elif model_type == 'EGARCH':
                model = arch_model(returns, vol='EGARCH', p=1, q=1, mean='Constant')
            elif model_type == 'GJR':
                model = arch_model(returns, vol='GARCH', p=1, q=1, o=1, mean='Constant')
            elif model_type == 'HARCH':
                model = arch_model(returns, vol='HARCH', lags=[1, 5, 22], mean='Constant')
            else:
                return None
            
            # Ajustar modelo
            res = model.fit(disp='off', show_warning=False)
            
            # Pronóstico de volatilidad
            forecast = res.forecast(horizon=5)
            vol_forecast = np.sqrt(forecast.variance.values[-1, :]) / 100  # Desescalar
            
            # Diagnósticos
            standardized_resids = res.resid / res.conditional_volatility
            ljung_box = stats.acorr_ljungbox(standardized_resids**2, lags=10, return_df=True)
            
            return {
                'model': res,
                'aic': res.aic,
                'bic': res.bic,
                'log_likelihood': res.loglikelihood,
                'params': res.params.to_dict(),
                'volatility_forecast': vol_forecast,
                'current_volatility': res.conditional_volatility.iloc[-1] / 100,
                'ljung_box_pvalue': ljung_box['lb_pvalue'].mean(),
                'arch_lm_pvalue': het_arch(standardized_resids)[1] if len(standardized_resids) > 10 else None
            }
            
        except Exception as e:
            logger.error(f"Error en _fit_single_garch: {e}")
            return None
    
    def calculate_volatility_surface(self, returns_dict: Dict[str, pd.Series],
                                    windows: List[int] = None) -> pd.DataFrame:
        """
        Calcula superficie de volatilidad para múltiples activos y ventanas
        Procesamiento paralelo masivo
        """
        if windows is None:
            windows = [5, 10, 20, 60, 120, 252]
        
        results = {}
        
        # Procesar cada activo en paralelo
        with ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
            futures = {}
            
            for symbol, returns in returns_dict.items():
                future = executor.submit(
                    self._calculate_asset_volatilities,
                    returns.values,
                    np.array(windows)
                )
                futures[future] = symbol
            
            # Recolectar resultados
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    vol_matrix = future.result()
                    for i, window in enumerate(windows):
                        col_name = f"{symbol}_vol_{window}d"
                        results[col_name] = vol_matrix[:, i]
                except Exception as e:
                    logger.error(f"Error calculando volatilidad para {symbol}: {e}")
        
        # Crear DataFrame con resultados
        if results:
            # Alinear longitudes
            max_len = max(len(v) for v in results.values())
            for key in results:
                if len(results[key]) < max_len:
                    results[key] = np.pad(results[key], (0, max_len - len(results[key])), 'constant', constant_values=np.nan)
            
            return pd.DataFrame(results)
        
        return pd.DataFrame()
    
    @staticmethod
    def _calculate_asset_volatilities(returns: np.ndarray, windows: np.ndarray) -> np.ndarray:
        """Calcula volatilidades para un activo usando Numba"""
        return calculate_rolling_volatility(returns, windows)

class CointegrationAnalysis:
    """Análisis de cointegración y relaciones de largo plazo"""
    
    def __init__(self):
        self.cache = data_cache
        logger.info("CointegrationAnalysis inicializado")
    
    def find_cointegrated_pairs(self, price_data: Dict[str, pd.Series],
                               significance: float = 0.05) -> List[Tuple[str, str, float]]:
        """
        Encuentra pares cointegrados usando test de Engle-Granger
        Procesamiento paralelo para todas las combinaciones
        """
        symbols = list(price_data.keys())
        n_symbols = len(symbols)
        
        if n_symbols < 2:
            return []
        
        # Generar todas las combinaciones de pares
        pairs = [(symbols[i], symbols[j]) 
                for i in range(n_symbols) 
                for j in range(i+1, n_symbols)]
        
        logger.info(f"Analizando {len(pairs)} pares para cointegración...")
        
        # Procesar pares en paralelo
        cointegrated_pairs = []
        
        with ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
            futures = {}
            
            for pair in pairs:
                future = executor.submit(
                    self._test_pair_cointegration,
                    price_data[pair[0]].values,
                    price_data[pair[1]].values,
                    significance
                )
                futures[future] = pair
            
            # Recolectar resultados
            for future in as_completed(futures):
                pair = futures[future]
                try:
                    p_value = future.result()
                    if p_value is not None and p_value < significance:
                        cointegrated_pairs.append((pair[0], pair[1], p_value))
                        logger.info(f"✓ Par cointegrado encontrado: {pair[0]}-{pair[1]} (p={p_value:.4f})")
                except Exception as e:
                    logger.error(f"Error analizando par {pair}: {e}")
        
        # Ordenar por p-value
        cointegrated_pairs.sort(key=lambda x: x[2])
        
        return cointegrated_pairs
    
    @staticmethod
    def _test_pair_cointegration(series1: np.ndarray, series2: np.ndarray,
                                significance: float) -> Optional[float]:
        """Test de cointegración para un par"""
        try:
            # Alinear series
            min_len = min(len(series1), len(series2))
            s1 = series1[-min_len:]
            s2 = series2[-min_len:]
            
            # Test de Engle-Granger
            score, pvalue, _ = coint(s1, s2)
            
            return pvalue if pvalue < significance else None
            
        except Exception:
            return None
    
    def johansen_test(self, price_df: pd.DataFrame, det_order: int = 0, k_ar: int = 1) -> Dict[str, Any]:
        """
        Test de Johansen para cointegración múltiple
        
        Args:
            price_df: DataFrame con precios de múltiples activos
            det_order: -1 (sin términos determinísticos), 0 (constante), 1 (tendencia lineal)
            k_ar: Número de lags
        """
        try:
            result = coint_johansen(price_df.values, det_order, k_ar)
            
            # Interpretar resultados
            trace_stats = result.lr1  # Trace statistics
            critical_values_trace = result.cvt  # Critical values at 90%, 95%, 99%
            eigen_stats = result.lr2  # Maximum eigenvalue statistics
            critical_values_eigen = result.cvm
            
            # Contar relaciones de cointegración
            n_coint_trace = sum(trace_stats > critical_values_trace[:, 1])  # 95% level
            n_coint_eigen = sum(eigen_stats > critical_values_eigen[:, 1])
            
            return {
                'n_cointegrating_relations': max(n_coint_trace, n_coint_eigen),
                'trace_statistics': trace_stats,
                'eigen_statistics': eigen_stats,
                'critical_values_95_trace': critical_values_trace[:, 1],
                'critical_values_95_eigen': critical_values_eigen[:, 1],
                'eigenvectors': result.evec,
                'eigenvalues': result.eig
            }
            
        except Exception as e:
            logger.error(f"Error en test de Johansen: {e}")
            return {}

class TimeSeriesAnalysis:
    """Análisis avanzado de series temporales"""
    
    def __init__(self):
        self.cache = data_cache
        self.executor = shared_process_pool
        logger.info(f"TimeSeriesAnalysis inicializado y usando pool de workers compartido.")
    
    def test_stationarity(self, series: pd.Series) -> Dict[str, Any]:
        """
        Batería completa de tests de estacionariedad
        
        Returns:
            Diccionario con resultados de múltiples tests
        """
        clean_series = series.dropna()
        
        results = {}
        
        # ADF Test
        adf_result = adfuller(clean_series, autolag='AIC')
        results['adf'] = {
            'statistic': adf_result[0],
            'pvalue': adf_result[1],
            'critical_values': adf_result[4],
            'is_stationary': adf_result[1] < 0.05
        }
        
        # KPSS Test
        from statsmodels.tsa.stattools import kpss
        kpss_result = kpss(clean_series, regression='c', nlags='auto')
        results['kpss'] = {
            'statistic': kpss_result[0],
            'pvalue': kpss_result[1],
            'critical_values': kpss_result[3],
            'is_stationary': kpss_result[1] > 0.05
        }
        
        # Phillips-Perron Test
        from arch.unitroot import PhillipsPerron
        pp = PhillipsPerron(clean_series)
        results['phillips_perron'] = {
            'statistic': pp.stat,
            'pvalue': pp.pvalue,
            'is_stationary': pp.pvalue < 0.05
        }
        
        # Conclusión
        stationary_count = sum([
            results['adf']['is_stationary'],
            results['kpss']['is_stationary'],
            results['phillips_perron']['is_stationary']
        ])
        
        results['conclusion'] = {
            'is_stationary': stationary_count >= 2,
            'confidence': stationary_count / 3
        }
        
        return results
    
    def detect_structural_breaks(self, series: pd.Series, 
                                n_breaks: int = None) -> Dict[str, Any]:
        """
        Detecta cambios estructurales en la serie temporal
        
        Args:
            series: Serie temporal
            n_breaks: Número de breaks a detectar (None para detección automática)
        """
        clean_series = series.dropna().values
        
        if len(clean_series) < 100:
            logger.warning("Serie muy corta para detección de breaks")
            return {}
        
        results = {}
        
        try:
            # Detección con diferentes métodos
            # Pelt (Pruned Exact Linear Time)
            algo_pelt = rpt.Pelt(model="rbf").fit(clean_series)
            if n_breaks:
                breaks_pelt = algo_pelt.predict(n_bkps=n_breaks)
            else:
                breaks_pelt = algo_pelt.predict(pen=10)
            
            # Binary Segmentation
            algo_binseg = rpt.Binseg(model="l2").fit(clean_series)
            breaks_binseg = algo_binseg.predict(n_bkps=n_breaks or 5)
            
            # Window sliding
            algo_window = rpt.Window(width=40, model="l2").fit(clean_series)
            breaks_window = algo_window.predict(n_bkps=n_breaks or 5)
            
            # Convertir índices a fechas
            if hasattr(series.index, 'to_timestamp'):
                dates = series.index
            else:
                dates = pd.date_range(start='2020-01-01', periods=len(series), freq='D')
            
            results = {
                'pelt': {
                    'break_points': breaks_pelt,
                    'break_dates': [dates[i-1] if i < len(dates) else dates[-1] 
                                  for i in breaks_pelt if i > 0]
                },
                'binseg': {
                    'break_points': breaks_binseg,
                    'break_dates': [dates[i-1] if i < len(dates) else dates[-1] 
                                  for i in breaks_binseg if i > 0]
                },
                'window': {
                    'break_points': breaks_window,
                    'break_dates': [dates[i-1] if i < len(dates) else dates[-1] 
                                  for i in breaks_window if i > 0]
                },
                'consensus_breaks': self._find_consensus_breaks(
                    [breaks_pelt, breaks_binseg, breaks_window]
                )
            }
            
        except Exception as e:
            logger.error(f"Error detectando breaks estructurales: {e}")
        
        return results
    
    @staticmethod
    def _find_consensus_breaks(breaks_list: List[List[int]], 
                              tolerance: int = 10) -> List[int]:
        """Encuentra breaks consensuados entre múltiples métodos"""
        all_breaks = []
        for breaks in breaks_list:
            all_breaks.extend(breaks)
        
        # Agrupar breaks cercanos
        all_breaks.sort()
        consensus = []
        
        for break_point in all_breaks:
            if not consensus or abs(break_point - consensus[-1]) > tolerance:
                consensus.append(break_point)
        
        return consensus
    
    def calculate_hurst_exponent(self, series: pd.Series) -> Dict[str, float]:
        """
        Calcula el exponente de Hurst para medir persistencia/memoria
        
        Returns:
            H < 0.5: Serie anti-persistente (mean-reverting)
            H = 0.5: Random walk
            H > 0.5: Serie persistente (trending)
        """
        clean_series = series.dropna().values
        
        try:
            # Método 1: R/S clásico
            H_rs, c, _ = compute_Hc(clean_series, kind='price', simplified=True)
            
            # Método 2: DFA (Detrended Fluctuation Analysis)
            from nolds import dfa
            H_dfa = dfa(clean_series)
            
            # Interpretación
            avg_H = (H_rs + H_dfa) / 2
            
            if avg_H < 0.4:
                interpretation = "Fuertemente anti-persistente (mean-reverting)"
            elif avg_H < 0.5:
                interpretation = "Anti-persistente"
            elif avg_H < 0.6:
                interpretation = "Random walk"
            elif avg_H < 0.7:
                interpretation = "Persistente"
            else:
                interpretation = "Fuertemente persistente (trending)"
            
            return {
                'hurst_rs': H_rs,
                'hurst_dfa': H_dfa,
                'hurst_average': avg_H,
                'interpretation': interpretation,
                'predictability': abs(avg_H - 0.5) * 2  # 0 = random, 1 = totalmente predecible
            }
            
        except Exception as e:
            logger.error(f"Error calculando Hurst: {e}")
            return {'hurst_average': 0.5, 'interpretation': 'No calculable'}
    
    def granger_causality_matrix(self, data_df: pd.DataFrame, 
                                 max_lag: int = 5) -> pd.DataFrame:
        """
        Calcula matriz de causalidad de Granger entre todas las variables
        """
        variables = data_df.columns
        n_vars = len(variables)
        
        # Matriz para almacenar p-values
        causality_matrix = pd.DataFrame(
            np.ones((n_vars, n_vars)),
            index=variables,
            columns=variables
        )
        
        # Test para cada par
        for i, var1 in enumerate(variables):
            for j, var2 in enumerate(variables):
                if i != j:
                    try:
                        test_data = data_df[[var1, var2]].dropna()
                        if len(test_data) > max_lag * 2:
                            result = grangercausalitytests(
                                test_data,
                                maxlag=max_lag,
                                verbose=False
                            )
                            # Tomar el p-value mínimo entre todos los lags
                            p_values = [result[lag][0]['ssr_ftest'][1] 
                                      for lag in range(1, max_lag + 1)]
                            causality_matrix.loc[var2, var1] = min(p_values)
                    except Exception:
                        pass
        
        return causality_matrix

class RegimeDetection:
    """Detección de regímenes de mercado usando modelos avanzados"""
    
    def __init__(self):
        self.cache = data_cache
        logger.info("RegimeDetection inicializado")
    
    def detect_markov_regimes(self, returns: pd.Series, 
                             n_regimes: int = 3) -> Dict[str, Any]:
        """
        Detecta regímenes usando Hidden Markov Models con Gaussian Mixture
        
        Args:
            returns: Serie de retornos
            n_regimes: Número de regímenes a detectar
        """
        clean_returns = returns.dropna().values.reshape(-1, 1)
        
        # Calcular features adicionales para mejor detección
        volatility = pd.Series(clean_returns.flatten()).rolling(20).std().fillna(0).values.reshape(-1, 1)
        
        # Combinar features
        features = np.hstack([clean_returns, volatility])
        
        # Ajustar Gaussian Mixture Model
        gmm = GaussianMixture(
            n_components=n_regimes,
            covariance_type='full',
            n_init=10,
            random_state=42
        )
        
        gmm.fit(features)
        
        # Predecir regímenes
        regimes = gmm.predict(features)
        probabilities = gmm.predict_proba(features)
        
        # Calcular estadísticas por régimen
        regime_stats = {}
        for i in range(n_regimes):
            mask = regimes == i
            if mask.any():
                regime_returns = clean_returns[mask]
                regime_stats[f'regime_{i}'] = {
                    'mean_return': np.mean(regime_returns),
                    'volatility': np.std(regime_returns),
                    'frequency': np.mean(mask),
                    'avg_duration': self._calculate_avg_duration(regimes, i)
                }
        
        # Matriz de transición
        transition_matrix = self._calculate_transition_matrix(regimes, n_regimes)
        
        # Clasificar regímenes
        sorted_regimes = sorted(regime_stats.items(), 
                              key=lambda x: x[1]['mean_return'])
        
        regime_names = {}
        if n_regimes == 3:
            regime_names[sorted_regimes[0][0]] = 'Bear'
            regime_names[sorted_regimes[1][0]] = 'Neutral'
            regime_names[sorted_regimes[2][0]] = 'Bull'
        elif n_regimes == 2:
            regime_names[sorted_regimes[0][0]] = 'Risk-Off'
            regime_names[sorted_regimes[1][0]] = 'Risk-On'
        
        return {
            'regimes': regimes,
            'probabilities': probabilities,
            'regime_stats': regime_stats,
            'transition_matrix': transition_matrix,
            'regime_names': regime_names,
            'current_regime': regimes[-1],
            'current_regime_prob': probabilities[-1],
            'model': gmm
        }
    
    @staticmethod
    def _calculate_avg_duration(regimes: np.ndarray, regime: int) -> float:
        """Calcula duración promedio de un régimen"""
        durations = []
        current_duration = 0
        
        for r in regimes:
            if r == regime:
                current_duration += 1
            else:
                if current_duration > 0:
                    durations.append(current_duration)
                    current_duration = 0
        
        if current_duration > 0:
            durations.append(current_duration)
        
        return np.mean(durations) if durations else 0
    
    @staticmethod
    def _calculate_transition_matrix(regimes: np.ndarray, 
                                    n_regimes: int) -> np.ndarray:
        """Calcula matriz de transición de Markov"""
        transitions = np.zeros((n_regimes, n_regimes))
        
        for i in range(len(regimes) - 1):
            transitions[regimes[i], regimes[i + 1]] += 1
        
        # Normalizar filas
        row_sums = transitions.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Evitar división por cero
        transitions = transitions / row_sums
        
        return transitions

class StatisticalAnalysis:
    """Clase principal que orquesta todos los análisis estadísticos"""
    
    def __init__(self):
        self.volatility = VolatilityModels()
        self.cointegration = CointegrationAnalysis()
        self.timeseries = TimeSeriesAnalysis()
        self.regime = RegimeDetection()
        self.cache = data_cache
        
        logger.info("StatisticalAnalysis inicializado con todos los módulos")
    
    def run_complete_analysis(self, data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
                             parallel: bool = True) -> Dict[str, Any]:
        """
        Ejecuta análisis estadístico completo en paralelo
        
        Args:
            data: DataFrame o diccionario de DataFrames
            parallel: Si ejecutar en paralelo
        """
        results = {
            'timestamp': datetime.now().isoformat(),
            'volatility': {},
            'cointegration': {},
            'stationarity': {},
            'regimes': {},
            'structural_breaks': {},
            'hurst': {}
        }
        
        # Convertir a diccionario si es necesario
        if isinstance(data, pd.DataFrame):
            data_dict = {'asset': data}
        else:
            data_dict = data
        
        # Preparar retornos
        returns_dict = {}
        prices_dict = {}
        
        for symbol, df in data_dict.items():
            if df is not None:
                if 'adjusted_close' in df.columns:
                    prices_dict[symbol] = df['adjusted_close']
                    returns_dict[symbol] = df['adjusted_close'].pct_change().dropna()
                elif 'close' in df.columns:
                    prices_dict[symbol] = df['close']
                    returns_dict[symbol] = df['close'].pct_change().dropna()
        
        if not returns_dict:
            logger.warning("No se encontraron datos de precios válidos")
            return results
        
        # Ejecutar análisis en paralelo
        if parallel:
            with ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
                futures = {}
                
                # Volatilidad GARCH
                for symbol, returns in returns_dict.items():
                    future = executor.submit(
                        self.volatility.fit_garch_family,
                        returns
                    )
                    futures[future] = ('volatility', symbol)
                
                # Estacionariedad
                for symbol, returns in returns_dict.items():
                    future = executor.submit(
                        self.timeseries.test_stationarity,
                        returns
                    )
                    futures[future] = ('stationarity', symbol)
                
                # Hurst
                for symbol, prices in prices_dict.items():
                    future = executor.submit(
                        self.timeseries.calculate_hurst_exponent,
                        prices
                    )
                    futures[future] = ('hurst', symbol)
                
                # Recolectar resultados
                for future in as_completed(futures):
                    analysis_type, symbol = futures[future]
                    try:
                        result = future.result(timeout=30)
                        if analysis_type == 'volatility':
                            results['volatility'][symbol] = result
                        elif analysis_type == 'stationarity':
                            results['stationarity'][symbol] = result
                        elif analysis_type == 'hurst':
                            results['hurst'][symbol] = result
                    except Exception as e:
                        logger.error(f"Error en {analysis_type} para {symbol}: {e}")
        
        # Análisis de cointegración (si hay múltiples activos)
        if len(prices_dict) > 1:
            results['cointegration']['pairs'] = self.cointegration.find_cointegrated_pairs(
                prices_dict
            )
            
            # Test de Johansen
            prices_df = pd.DataFrame(prices_dict).dropna()
            if not prices_df.empty:
                results['cointegration']['johansen'] = self.cointegration.johansen_test(
                    prices_df
                )
        
        # Detección de regímenes para el primer activo
        first_symbol = list(returns_dict.keys())[0]
        results['regimes'] = self.regime.detect_markov_regimes(
            returns_dict[first_symbol]
        )
        
        # Guardar en caché
        cache_key = f"statistical_analysis_{datetime.now():%Y%m%d}"
        self.cache.cache_analysis(cache_key, results, expiry_hours=24)
        
        return results
    
    def generate_trading_signals(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Genera señales de trading basadas en el análisis estadístico
        
        Args:
            analysis_results: Resultados del análisis completo
        """
        signals = {
            'timestamp': datetime.now().isoformat(),
            'signals': []
        }
        
        # Señal basada en volatilidad
        for symbol, vol_data in analysis_results.get('volatility', {}).items():
            if isinstance(vol_data, dict) and 'best_params' in vol_data:
                current_vol = vol_data['best_params'].get('current_volatility', 0)
                forecast_vol = vol_data['best_params'].get('volatility_forecast', [0])[0]
                
                if forecast_vol > current_vol * 1.2:  # Volatilidad creciente
                    signals['signals'].append({
                        'symbol': symbol,
                        'type': 'VOLATILITY_SPIKE',
                        'action': 'REDUCE_POSITION',
                        'confidence': min(forecast_vol / current_vol, 2.0) / 2.0,
                        'reason': f"Volatilidad pronosticada ({forecast_vol:.2%}) > actual ({current_vol:.2%})"
                    })
        
        # Señal basada en régimen
        regime_data = analysis_results.get('regimes', {})
        if regime_data and 'current_regime' in regime_data:
            current_regime = regime_data['current_regime']
            regime_names = regime_data.get('regime_names', {})
            regime_name = regime_names.get(f'regime_{current_regime}', 'Unknown')
            
            if regime_name == 'Bear':
                signals['signals'].append({
                    'type': 'REGIME_CHANGE',
                    'action': 'DEFENSIVE',
                    'confidence': regime_data.get('current_regime_prob', [0])[current_regime],
                    'reason': f"Mercado en régimen {regime_name}"
                })
            elif regime_name == 'Bull':
                signals['signals'].append({
                    'type': 'REGIME_CHANGE',
                    'action': 'AGGRESSIVE',
                    'confidence': regime_data.get('current_regime_prob', [0])[current_regime],
                    'reason': f"Mercado en régimen {regime_name}"
                })
        
        # Señal basada en cointegración
        coint_pairs = analysis_results.get('cointegration', {}).get('pairs', [])
        for pair in coint_pairs[:3]:  # Top 3 pares
            if pair[2] < 0.01:  # P-value muy bajo
                signals['signals'].append({
                    'type': 'PAIRS_TRADING',
                    'action': 'OPEN_PAIR',
                    'symbols': [pair[0], pair[1]],
                    'confidence': 1 - pair[2],
                    'reason': f"Fuerte cointegración (p={pair[2]:.4f})"
                })
        
        return signals
    
    def __del__(self):
        """Limpia los pools al destruir el objeto"""
        try:
            if hasattr(self, 'thread_pool') and self.thread_pool:
                self.thread_pool.shutdown(wait=False)
            if hasattr(self, 'process_pool') and self.process_pool:
                self.process_pool.shutdown(wait=False)
        except:
            pass  # Ignorar errores en el destructor

# Instancia singleton global
statistical_analysis = StatisticalAnalysis()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE ANÁLISIS ESTADÍSTICO ===")
    
    # Generar datos de prueba
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=1000, freq='D')
    
    # Simular 3 activos con diferentes características
    test_data = {}
    
    # Activo 1: Tendencia alcista con volatilidad creciente
    prices1 = 100 * np.exp(np.cumsum(np.random.randn(1000) * 0.02 + 0.001))
    test_data['ASSET1'] = pd.DataFrame({
        'close': prices1,
        'adjusted_close': prices1
    }, index=dates)
    
    # Activo 2: Mean-reverting
    prices2 = 100 + np.cumsum(np.random.randn(1000) * 0.5 - 0.5 * (np.cumsum(np.random.randn(1000)) - 100))
    test_data['ASSET2'] = pd.DataFrame({
        'close': prices2,
        'adjusted_close': prices2
    }, index=dates)
    
    # Activo 3: Cointegrado con Activo 1
    prices3 = prices1 * 0.8 + np.random.randn(1000) * 5 + 20
    test_data['ASSET3'] = pd.DataFrame({
        'close': prices3,
        'adjusted_close': prices3
    }, index=dates)
    
    print("\n📊 Ejecutando análisis completo en paralelo...")
    results = statistical_analysis.run_complete_analysis(test_data, parallel=True)
    
    print("\n📈 Resultados de Volatilidad:")
    for symbol, vol_data in results['volatility'].items():
        if isinstance(vol_data, dict) and 'best_model' in vol_data:
            print(f"  {symbol}: Mejor modelo = {vol_data['best_model']}")
            if 'best_params' in vol_data:
                print(f"    Volatilidad actual: {vol_data['best_params'].get('current_volatility', 0):.2%}")
    
    print("\n🔗 Pares Cointegrados:")
    for pair in results['cointegration'].get('pairs', [])[:5]:
        print(f"  {pair[0]}-{pair[1]}: p-value = {pair[2]:.4f}")
    
    print("\n📊 Régimen de Mercado Actual:")
    regime_data = results.get('regimes', {})
    if regime_data:
        current = regime_data.get('current_regime', -1)
        names = regime_data.get('regime_names', {})
        print(f"  Régimen: {names.get(f'regime_{current}', 'Unknown')}")
    
    print("\n🎯 Señales de Trading Generadas:")
    signals = statistical_analysis.generate_trading_signals(results)
    for signal in signals['signals']:
        print(f"  {signal['type']}: {signal['action']} (confianza: {signal.get('confidence', 0):.2f})")
# src/analysis/econophysics.py
"""
Sistema de análisis de econofísica avanzado
Implementa teoría del caos, fractales, criticalidad auto-organizada y más
Utiliza paralelización masiva para cálculos complejos
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import lru_cache
import multiprocessing as mp
import warnings
import logging

# Análisis de caos y complejidad
import nolds  # Análisis no lineal
from hurst import compute_Hc  # Exponente de Hurst
import emd

from .econophysics_helpers import calculate_lyapunov_parallel, calculate_correlation_dimension, calculate_multifractal_spectrum
from hurst import compute_Hc



class EMD:
    def __init__(self):
        pass
    
    def emd(self, signal):
        return emd.sift.sift(signal)

import pywt  # Wavelets
from scipy import stats, signal, optimize
from scipy.spatial.distance import pdist, squareform
from scipy.stats import levy_stable, powerlaw
from sklearn.neighbors import NearestNeighbors
import powerlaw as pl  # Para análisis de leyes de potencia
import numba
from numba import jit, prange, cuda
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Visualización
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Importar configuración
from src.core.config_manager import config_manager, data_cache

# Configuración
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


NUM_CORES = mp.cpu_count()
MAX_WORKERS = max(1, NUM_CORES - 1)

# Funciones optimizadas con Numba
@jit(nopython=True, parallel=True, cache=True)
def calculate_lyapunov_parallel(data: np.ndarray, m: int, tau: int, n_neighbors: int) -> np.ndarray:
    """
    Calcula exponente de Lyapunov usando paralelización
    Mide la sensibilidad a condiciones iniciales (caos)
    """
    n = len(data)
    n_embed = n - (m - 1) * tau
    
    if n_embed <= 0:
        return np.array([0.0])
    
    # Crear matriz de embedding
    embedded = np.zeros((n_embed, m))
    for i in prange(n_embed):
        for j in range(m):
            embedded[i, j] = data[i + j * tau]
    
    # Calcular distancias entre puntos
    lyapunov_exp = np.zeros(n_embed - 1)
    
    for i in prange(n_embed - 1):
        distances = np.zeros(n_embed)
        for j in range(n_embed):
            dist = 0.0
            for k in range(m):
                dist += (embedded[i, k] - embedded[j, k]) ** 2
            distances[j] = np.sqrt(dist)
        
        # Encontrar vecinos más cercanos
        sorted_indices = np.argsort(distances)
        
        # Calcular divergencia exponencial
        div_sum = 0.0
        count = 0
        for j in range(1, min(n_neighbors + 1, n_embed)):
            if sorted_indices[j] < n_embed - 1:
                initial_dist = distances[sorted_indices[j]]
                if initial_dist > 0:
                    next_dist = 0.0
                    for k in range(m):
                        next_dist += (embedded[i + 1, k] - embedded[sorted_indices[j] + 1, k]) ** 2
                    next_dist = np.sqrt(next_dist)
                    
                    if next_dist > 0:
                        div_sum += np.log(next_dist / initial_dist)
                        count += 1
        
        if count > 0:
            lyapunov_exp[i] = div_sum / count
    
    return lyapunov_exp

@jit(nopython=True, cache=True)
def calculate_correlation_dimension(data: np.ndarray, m: int, tau: int, r_values: np.ndarray) -> np.ndarray:
    """
    Calcula dimensión de correlación (medida de complejidad fractal)
    """
    n = len(data)
    n_embed = n - (m - 1) * tau
    
    # Crear matriz de embedding
    embedded = np.zeros((n_embed, m))
    for i in range(n_embed):
        for j in range(m):
            embedded[i, j] = data[i + j * tau]
    
    # Calcular función de correlación para diferentes radios
    correlation_sum = np.zeros(len(r_values))
    
    for r_idx, r in enumerate(r_values):
        count = 0
        for i in range(n_embed):
            for j in range(i + 1, n_embed):
                dist = 0.0
                for k in range(m):
                    dist += (embedded[i, k] - embedded[j, k]) ** 2
                dist = np.sqrt(dist)
                
                if dist < r:
                    count += 1
        
        if n_embed > 1:
            correlation_sum[r_idx] = 2.0 * count / (n_embed * (n_embed - 1))
    
    return correlation_sum

@jit(nopython=True, parallel=True, cache=True)
def calculate_multifractal_spectrum(data: np.ndarray, q_values: np.ndarray, scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula espectro multifractal usando método de box-counting
    """
    n = len(data)
    n_q = len(q_values)
    n_scales = len(scales)
    
    tau = np.zeros((n_q, n_scales))
    
    for q_idx in prange(n_q):
        q = q_values[q_idx]
        
        for scale_idx in range(n_scales):
            scale = int(scales[scale_idx])
            n_boxes = n // scale
            
            if n_boxes < 2:
                continue
            
            partition_sum = 0.0
            
            for box in range(n_boxes):
                start = box * scale
                end = min(start + scale, n)
                
                if end > start:
                    box_data = data[start:end]
                    box_max = np.max(box_data)
                    box_min = np.min(box_data)
                    box_range = box_max - box_min
                    
                    if box_range > 0:
                        # Probabilidad normalizada
                        p = box_range / np.sum(np.abs(data))
                        if p > 0:
                            if q == 1:
                                partition_sum += p * np.log(p)
                            else:
                                partition_sum += p ** q
            
            if q == 1:
                tau[q_idx, scale_idx] = -partition_sum
            else:
                if partition_sum > 0:
                    tau[q_idx, scale_idx] = (1 / (q - 1)) * np.log(partition_sum)
    
    # Calcular dimensiones generalizadas
    D_q = np.zeros(n_q)
    for q_idx in range(n_q):
        # Ajuste lineal log-log
        valid_idx = tau[q_idx, :] != 0
        if np.sum(valid_idx) > 2:
            log_scales = np.log(scales[valid_idx])
            log_tau = tau[q_idx, valid_idx]
            
            # Regresión lineal simple
            n_valid = np.sum(valid_idx)
            x_mean = np.mean(log_scales)
            y_mean = np.mean(log_tau)
            
            numerator = 0.0
            denominator = 0.0
            for i in range(len(log_scales)):
                numerator += (log_scales[i] - x_mean) * (log_tau[i] - y_mean)
                denominator += (log_scales[i] - x_mean) ** 2
            
            if denominator > 0:
                D_q[q_idx] = numerator / denominator
    
    return tau, D_q

class ChaosAnalysis:
    """Análisis de sistemas caóticos y dinámicas no lineales"""
    
    def __init__(self):
        self.cache = data_cache
        logger.info(f"ChaosAnalysis inicializado")
    
    def calculate_lyapunov_exponent(self, series: pd.Series,
                                   embedding_dim: int = 3,
                                   time_delay: int = 1) -> Dict[str, float]:
        """
        Calcula el máximo exponente de Lyapunov
        Positivo = caótico, Negativo = estable
        """
        clean_series = series.dropna().values
        
        if len(clean_series) < 100:
            logger.warning("Serie muy corta para análisis de Lyapunov")
            return {'lyapunov': 0, 'is_chaotic': False}
        
        try:
            # Método 1: Rosenstein algorithm (nolds)
            lyap_r = nolds.lyap_r(clean_series, emb_dim=embedding_dim, lag=time_delay)
            
            # Método 2: Implementación paralela propia
            lyap_parallel = calculate_lyapunov_parallel(
                clean_series, 
                embedding_dim, 
                time_delay,
                n_neighbors=5
            )
            lyap_custom = np.mean(lyap_parallel[lyap_parallel > 0]) if len(lyap_parallel) > 0 else 0
            
            # Promedio de métodos
            lyapunov = (lyap_r + lyap_custom) / 2
            
            return {
                'lyapunov': lyapunov,
                'lyapunov_rosenstein': lyap_r,
                'lyapunov_custom': lyap_custom,
                'is_chaotic': lyapunov > 0.01,  # Umbral para considerar caótico
                'predictability_horizon': 1 / lyapunov if lyapunov > 0 else np.inf
            }
            
        except Exception as e:
            logger.error(f"Error calculando Lyapunov: {e}")
            return {'lyapunov': 0, 'is_chaotic': False}
    
    def phase_space_reconstruction(self, series: pd.Series,
                                  embedding_dim: int = 3,
                                  time_delay: int = None) -> Dict[str, Any]:
        """
        Reconstrucción del espacio de fases usando teorema de Takens
        """
        clean_series = series.dropna().values
        
        # Determinar delay óptimo si no se especifica
        if time_delay is None:
            time_delay = self._find_optimal_delay(clean_series)
        
        # Crear matriz de embedding
        n = len(clean_series)
        n_points = n - (embedding_dim - 1) * time_delay
        
        if n_points <= 0:
            return {}
        
        embedded = np.zeros((n_points, embedding_dim))
        for i in range(n_points):
            for j in range(embedding_dim):
                embedded[i, j] = clean_series[i + j * time_delay]
        
        # Calcular propiedades del atractor
        # Dimensión de correlación
        r_values = np.logspace(-2, 0, 20) * np.std(clean_series)
        corr_sum = calculate_correlation_dimension(
            clean_series, 
            embedding_dim, 
            time_delay, 
            r_values
        )
        
        # Estimar dimensión fractal del atractor
        valid_idx = (corr_sum > 0) & (corr_sum < 1)
        if np.sum(valid_idx) > 2:
            log_r = np.log(r_values[valid_idx])
            log_c = np.log(corr_sum[valid_idx])
            
            # Ajuste lineal para obtener pendiente (dimensión de correlación)
            slope, intercept = np.polyfit(log_r, log_c, 1)
            correlation_dimension = slope
        else:
            correlation_dimension = 0
        
        # Calcular recurrencia
        recurrence_rate = self._calculate_recurrence_rate(embedded)
        
        return {
            'embedded_matrix': embedded,
            'time_delay': time_delay,
            'embedding_dimension': embedding_dim,
            'correlation_dimension': correlation_dimension,
            'recurrence_rate': recurrence_rate,
            'attractor_complexity': correlation_dimension / embedding_dim if embedding_dim > 0 else 0
        }
    
    def _find_optimal_delay(self, series: np.ndarray) -> int:
        """Encuentra delay óptimo usando información mutua"""
        max_lag = min(100, len(series) // 10)
        mi_values = []
        
        for lag in range(1, max_lag):
            # Calcular información mutua
            x = series[:-lag]
            y = series[lag:]
            
            # Discretizar para calcular MI
            n_bins = 20
            hist_2d, _, _ = np.histogram2d(x, y, bins=n_bins)
            hist_x = np.histogram(x, bins=n_bins)[0]
            hist_y = np.histogram(y, bins=n_bins)[0]
            
            # Normalizar
            p_xy = hist_2d / np.sum(hist_2d)
            p_x = hist_x / np.sum(hist_x)
            p_y = hist_y / np.sum(hist_y)
            
            # Calcular MI
            mi = 0
            for i in range(n_bins):
                for j in range(n_bins):
                    if p_xy[i, j] > 0 and p_x[i] > 0 and p_y[j] > 0:
                        mi += p_xy[i, j] * np.log(p_xy[i, j] / (p_x[i] * p_y[j]))
            
            mi_values.append(mi)
        
        # Encontrar primer mínimo local
        for i in range(1, len(mi_values) - 1):
            if mi_values[i] < mi_values[i-1] and mi_values[i] < mi_values[i+1]:
                return i + 1
        
        return 5  # Default si no se encuentra mínimo
    
    def _calculate_recurrence_rate(self, embedded: np.ndarray,
                                  threshold: float = 0.1) -> float:
        """Calcula tasa de recurrencia del sistema"""
        n_points = len(embedded)
        if n_points < 2:
            return 0
        
        # Calcular matriz de distancias
        distances = pdist(embedded, metric='euclidean')
        distance_matrix = squareform(distances)
        
        # Normalizar por distancia máxima
        max_dist = np.max(distance_matrix)
        if max_dist > 0:
            distance_matrix /= max_dist
        
        # Contar recurrencias
        recurrence_matrix = distance_matrix < threshold
        recurrence_count = np.sum(recurrence_matrix) - n_points  # Excluir diagonal
        
        # Tasa de recurrencia
        recurrence_rate = recurrence_count / (n_points * (n_points - 1))
        
        return recurrence_rate

class FractalAnalysis:
    """
    Análisis fractal y multifractal de series financieras.
    Esta clase ahora solo contiene métodos estáticos para cálculos puros.
    """

    def __init__(self):
        # FIX: Se ha eliminado el ProcessPoolExecutor de esta clase auxiliar.
        logger.info(f"FractalAnalysis inicializado como un módulo de cálculo.")

    @staticmethod
    def calculate_fractal_dimensions(series: pd.Series) -> Dict[str, Any]:
        """
        Calcula múltiples dimensiones fractales.
        """
        clean_series = series.dropna().values
        if len(clean_series) < 20: # Umbral mínimo para cálculos robustos
            logger.warning("Serie muy corta para análisis fractal.")
            return {
                'hausdorff': 1.0, 'higuchi': 1.0, 'katz': 1.0, 'petrosian': 1.0,
                'average_dimension': 1.0, 'complexity': 'LOW'
            }

        results = {}

        # FIX: Llamadas a los métodos ahora estáticos
        results['hausdorff'] = FractalAnalysis._box_counting_dimension(clean_series)
        results['higuchi'] = FractalAnalysis._higuchi_dimension(clean_series)
        results['katz'] = FractalAnalysis._katz_dimension(clean_series)
        results['petrosian'] = FractalAnalysis._petrosian_dimension(clean_series)

        dims = [v for v in results.values() if v > 0 and not np.isnan(v)]
        results['average_dimension'] = np.mean(dims) if dims else 1.0

        avg_dim = results['average_dimension']
        if avg_dim < 1.3:
            results['complexity'] = 'LOW'
        elif avg_dim < 1.5:
            results['complexity'] = 'MEDIUM'
        else:
            results['complexity'] = 'HIGH'
        
        return results

    @staticmethod
    def _box_counting_dimension(series: np.ndarray) -> float:
        """Calcula dimensión de box-counting."""
        n = len(series)
        
        # Normalizar serie para que encaje en un cuadrado unitario
        if np.ptp(series) == 0: return 1.0
        normalized = (series - np.min(series)) / np.ptp(series)
        
        scales = np.floor(np.logspace(np.log10(10), np.log10(n/2), num=15)).astype(int)
        counts = []
        valid_scales = []

        for scale in scales:
            if scale < 2: continue
            
            n_boxes = (n // scale)
            occupied = 0
            for i in range(n_boxes):
                start = i * scale
                end = start + scale
                box_range = np.ptp(normalized[start:end])
                occupied += np.ceil(box_range * scale)
            
            if occupied > 0:
                counts.append(occupied)
                valid_scales.append(scale)
        
        if len(counts) < 2: return 1.0

        coeffs = np.polyfit(np.log(valid_scales), np.log(counts), 1)
        return -coeffs[0]

    @staticmethod
    def _higuchi_dimension(series: np.ndarray, kmax: int = 10) -> float:
        """Calcula dimensión fractal de Higuchi."""
        n = len(series)
        lk = []
        x = []

        for k in range(1, kmax + 1):
            lm = []
            for m in range(k):
                L = 0
                n_k = int(np.floor((n - (m + 1)) / k))
                if n_k < 1: continue
                
                indices = np.arange(1, n_k + 1)
                L = np.sum(np.abs(series[m + indices * k] - series[m + (indices - 1) * k]))
                
                L = (L * (n - 1)) / (n_k * k)
                lm.append(L)
            
            if lm:
                lk.append(np.mean(lm))
                x.append(np.log(1 / k))

        if len(lk) < 2: return 1.0
        
        coeffs = np.polyfit(x, np.log(lk), 1)
        return coeffs[0]

    @staticmethod
    def _katz_dimension(series: np.ndarray) -> float:
        """Calcula dimensión fractal de Katz."""
        n = len(series) - 1
        if n == 0: return 1.0
        
        L = np.sum(np.sqrt(1 + np.diff(series)**2))
        d = np.max(np.abs(series - series[0]))
        
        if d > 0:
            return np.log10(n) / (np.log10(n) + np.log10(d / L))
        
        return 1.0

    @staticmethod
    def _petrosian_dimension(series: np.ndarray) -> float:
        """Calcula dimensión fractal de Petrosian."""
        diff = np.diff(series)
        sign_changes = np.sum(np.abs(np.diff(np.sign(diff)))) // 2
        
        n = len(series)
        return np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * sign_changes)))
    
    @staticmethod
    def multifractal_analysis(series: pd.Series, q_range: Tuple[float, float] = (-5, 5)) -> Dict[str, Any]:
        """Análisis multifractal completo."""
        clean_series = series.dropna().values
        
        q_values = np.linspace(q_range[0], q_range[1], 21)
        min_scale = 10
        max_scale = len(clean_series) // 4
        if max_scale <= min_scale:
            return {'is_multifractal': False}
            
        scales = np.logspace(np.log10(min_scale), np.log10(max_scale), 20).astype(int)
        
        # Asumiendo que la función Numba está disponible
        tau, D_q = calculate_multifractal_spectrum(clean_series, q_values, scales)
        
        # Evitar divisiones por cero en np.gradient
        if len(q_values) < 2: return {'is_multifractal': False}

        h_q = np.gradient(tau.mean(axis=1), q_values)
        alpha = h_q
        f_alpha = q_values * alpha - tau.mean(axis=1)
        
        alpha_range = np.ptp(alpha) if alpha.size > 0 else 0
        
        return {
            'q_values': q_values, 'D_q': D_q, 'h_q': h_q, 'alpha': alpha, 'f_alpha': f_alpha,
            'multifractal_width': alpha_range, 'is_multifractal': alpha_range > 0.1,
        }

class PowerLawAnalysis:
    """
    Análisis de leyes de potencia y criticalidad auto-organizada.
    Esta clase ahora solo contiene métodos estáticos para cálculos puros.
    """

    def __init__(self):
        # FIX: El constructor está limpio y no crea objetos complejos.
        logger.info("PowerLawAnalysis inicializado como un módulo de cálculo.")

    @staticmethod
    def fit_power_law(data: pd.Series, xmin: float = None) -> Dict[str, Any]:
        """
        Ajusta distribución de ley de potencia y realiza tests estadísticos.
        """
        # Se asegura de que los datos sean positivos para el análisis de ley de potencia
        clean_data = np.abs(data.dropna().values)
        clean_data = clean_data[clean_data > 0]

        if len(clean_data) < 100:
            logger.warning("Datos insuficientes para análisis de ley de potencia.")
            return {
                'is_power_law': False,
                'tail_heaviness': 'LIGHT',
                'alpha': 0,
            }

        try:
            fit = pl.Fit(clean_data, xmin=xmin, discrete=False, verbose=False)

            alpha = fit.power_law.alpha
            xmin_optimal = fit.power_law.xmin
            D_statistic = fit.power_law.D

            R_lognormal, p_lognormal = fit.distribution_compare('power_law', 'lognormal')
            R_exp, p_exp = fit.distribution_compare('power_law', 'exponential')

            tail_data = clean_data[clean_data >= xmin_optimal]
            
            # FIX: Llamadas a los métodos ahora estáticos
            hill = PowerLawAnalysis._hill_estimator(tail_data)
            pickands = PowerLawAnalysis._pickands_estimator(tail_data)

            return {
                'alpha': alpha,
                'xmin': xmin_optimal,
                'D_statistic': D_statistic,
                'hill_estimator': hill,
                'pickands_estimator': pickands,
                'tail_index_average': (alpha + hill + pickands) / 3,
                'vs_lognormal': {'R': R_lognormal, 'p_value': p_lognormal},
                'vs_exponential': {'R': R_exp, 'p_value': p_exp},
                'is_power_law': R_lognormal > 0 and p_lognormal < 0.1,
                'tail_heaviness': 'HEAVY' if alpha < 2.5 else 'MEDIUM' if alpha < 3.5 else 'LIGHT'
            }
        except Exception as e:
            logger.error(f"Error en ajuste de ley de potencia: {e}")
            return {'is_power_law': False, 'tail_heaviness': 'ERROR', 'alpha': 0}

    @staticmethod
    def _hill_estimator(data: np.ndarray) -> float:
        """Estimador de Hill para el índice de cola."""
        if len(data) < 3: return 1.0
        sorted_data = np.sort(data)
        n = len(sorted_data)
        k = int(np.sqrt(n))
        if k < 2: k = len(data) - 1
        
        log_data = np.log(sorted_data)
        hill_sum = np.sum(log_data[n-k:]) - k * log_data[n-k-1]
        
        return k / hill_sum if hill_sum > 0 else 1.0

    @staticmethod
    def _pickands_estimator(data: np.ndarray) -> float:
        """Estimador de Pickands para el índice de cola."""
        sorted_data = np.sort(data)
        n = len(sorted_data)
        k = int(n / 4) # Según la definición clásica de Pickands
        if k < 1: return 1.0

        x_k = sorted_data[n - k - 1]
        x_2k = sorted_data[n - 2 * k - 1]
        x_4k = sorted_data[n - 4 * k - 1]

        denominator = np.log((x_k - x_2k) / (x_2k - x_4k))
        if denominator == 0: return 1.0

        return (1 / np.log(2)) * denominator
        
    @staticmethod
    def detect_self_organized_criticality(series: pd.Series) -> Dict[str, Any]:
        """
        Detecta signos de criticalidad auto-organizada (SOC).
        """
        clean_series = series.dropna()
        results = {}

        # FIX: Llamadas a los métodos ahora estáticos
        avalanches = PowerLawAnalysis._detect_avalanches(clean_series.values)
        if avalanches and len(avalanches) > 50:
            sizes = pd.Series([a['size'] for a in avalanches])
            durations = pd.Series([a['duration'] for a in avalanches])
            
            size_pl = PowerLawAnalysis.fit_power_law(sizes)
            duration_pl = PowerLawAnalysis.fit_power_law(durations)
            
            results['avalanche_size_alpha'] = size_pl.get('alpha', 0)
            results['avalanche_duration_alpha'] = duration_pl.get('alpha', 0)
            results['has_power_law_avalanches'] = size_pl.get('is_power_law', False)
        else:
            results['has_power_law_avalanches'] = False

        hurst = PowerLawAnalysis._calculate_hurst_exponent(clean_series.values)
        results['hurst_exponent'] = hurst
        results['has_long_range_correlations'] = abs(hurst - 0.5) > 0.1

        pink_noise_exp = PowerLawAnalysis._check_pink_noise(clean_series.values)
        results['power_spectrum_exponent'] = pink_noise_exp
        results['has_1f_spectrum'] = 0.5 < pink_noise_exp < 1.5

        soc_indicators = [
            results.get('has_power_law_avalanches', False),
            results.get('has_long_range_correlations', False),
            results.get('has_1f_spectrum', False)
        ]
        
        results['soc_score'] = sum(soc_indicators) / len(soc_indicators)
        results['exhibits_soc'] = results['soc_score'] > 0.66 # Requerir al menos 2 de 3
        
        return results

    @staticmethod
    def _detect_avalanches(series: np.ndarray, threshold: float = None) -> List[Dict]:
        """Detecta avalanchas (eventos extremos) en la serie."""
        if threshold is None:
            threshold = np.std(series)
            
        avalanches = []
        in_avalanche = False
        current_avalanche = {}

        for i, value in enumerate(np.abs(np.diff(series))):
            if value > threshold:
                if not in_avalanche:
                    in_avalanche = True
                    current_avalanche = {'start': i, 'size': value, 'duration': 1}
                else:
                    current_avalanche['size'] += value
                    current_avalanche['duration'] += 1
            elif in_avalanche:
                avalanches.append(current_avalanche)
                in_avalanche = False
        
        if in_avalanche:
            avalanches.append(current_avalanche)
            
        return avalanches

    @staticmethod
    def _calculate_hurst_exponent(series: np.ndarray) -> float:
        """Calcula exponente de Hurst usando la librería `hurst`."""
        if len(series) < 100: return 0.5
        try:
            H, _, _ = compute_Hc(series, kind='price', simplified=True)
            return H
        except Exception:
            return 0.5

    @staticmethod
    def _check_pink_noise(series: np.ndarray) -> float:
        """Verifica si la serie tiene espectro 1/f (pink noise)."""
        if len(series) < 100: return 0.0
        
        freqs, psd = signal.periodogram(series)
        freqs, psd = freqs[1:], psd[1:] # Ignorar frecuencia cero

        valid_idx = (freqs > 0) & (psd > 0)
        if np.sum(valid_idx) > 10:
            log_freqs = np.log10(freqs[valid_idx])
            log_psd = np.log10(psd[valid_idx])
            
            try:
                slope, _ = np.polyfit(log_freqs, log_psd, 1)
                return -slope
            except np.linalg.LinAlgError:
                return 0.0
        
        return 0.0

class WaveletAnalysis:
    """Análisis wavelet para descomposición tiempo-frecuencia"""
    
    def __init__(self):
        self.cache = data_cache
        logger.info("WaveletAnalysis inicializado")
    
    def continuous_wavelet_transform(self, series: pd.Series,
                                    wavelet: str = 'morl',
                                    scales: np.ndarray = None) -> Dict[str, Any]:
        """
        Transformada wavelet continua para análisis tiempo-frecuencia
        """
        clean_series = series.dropna().values
        
        if scales is None:
            scales = np.arange(1, min(128, len(clean_series) // 4))
        
        # CWT
        coefficients, frequencies = pywt.cwt(clean_series, scales, wavelet)
        
        # Espectro de potencia wavelet
        power = np.abs(coefficients) ** 2
        
        # Escala dominante en cada tiempo
        dominant_scales = scales[np.argmax(power, axis=0)]
        
        # Coherencia wavelet global
        global_power = np.mean(power, axis=1)
        
        return {
            'coefficients': coefficients,
            'power': power,
            'scales': scales,
            'frequencies': frequencies,
            'dominant_scales': dominant_scales,
            'global_power': global_power,
            'dominant_frequency': frequencies[np.argmax(global_power)]
        }
    
    def discrete_wavelet_decomposition(self, series: pd.Series,
                                      wavelet: str = 'db4',
                                      level: int = None) -> Dict[str, Any]:
        """
        Descomposición wavelet discreta multinivel
        """
        clean_series = series.dropna().values
        
        # Determinar nivel máximo si no se especifica
        if level is None:
            level = pywt.dwt_max_level(len(clean_series), wavelet)
            level = min(level, 10)  # Limitar a 10 niveles
        
        # Descomposición
        coeffs = pywt.wavedec(clean_series, wavelet, level=level)
        
        # Reconstruir componentes
        components = {}
        for i in range(level + 1):
            if i == 0:
                # Aproximación
                rec_coeffs = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
                components[f'A{level}'] = pywt.waverec(rec_coeffs, wavelet)[:len(clean_series)]
            else:
                # Detalles
                rec_coeffs = [np.zeros_like(coeffs[0])]
                for j in range(1, level + 1):
                    if j == i:
                        rec_coeffs.append(coeffs[j])
                    else:
                        rec_coeffs.append(np.zeros_like(coeffs[j]))
                components[f'D{level - i + 1}'] = pywt.waverec(rec_coeffs, wavelet)[:len(clean_series)]
        
        # Energía por nivel
        energy = {}
        total_energy = np.sum(clean_series ** 2)
        
        for name, comp in components.items():
            energy[name] = np.sum(comp ** 2) / total_energy
        
        return {
            'coefficients': coeffs,
            'components': components,
            'energy_distribution': energy,
            'level': level,
            'wavelet': wavelet
        }

class EconophysicsVisualization:
    """Visualización de análisis de econofísica"""
    
    def __init__(self):
        logger.info("EconophysicsVisualization inicializado")
    
    def plot_phase_space(self, embedded_matrix: np.ndarray,
                        title: str = "Phase Space Reconstruction") -> go.Figure:
        """Visualiza el espacio de fases reconstruido en 3D"""
        if embedded_matrix.shape[1] < 3:
            logger.warning("Se necesitan al menos 3 dimensiones para visualización 3D")
            return go.Figure()
        
        fig = go.Figure(data=[go.Scatter3d(
            x=embedded_matrix[:, 0],
            y=embedded_matrix[:, 1],
            z=embedded_matrix[:, 2],
            mode='lines+markers',
            marker=dict(
                size=2,
                color=np.arange(len(embedded_matrix)),
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Time")
            ),
            line=dict(
                color='rgba(100, 100, 100, 0.5)',
                width=1
            ),
            name='Trajectory'
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title="X(t)",
                yaxis_title="X(t+τ)",
                zaxis_title="X(t+2τ)"
            ),
            height=700
        )
        
        return fig
    
    def plot_multifractal_spectrum(self, mf_results: Dict) -> go.Figure:
        """Visualiza el espectro multifractal"""
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Generalized Dimensions D(q)', 'Singularity Spectrum f(α)')
        )
        
        # D(q) vs q
        fig.add_trace(
            go.Scatter(
                x=mf_results['q_values'],
                y=mf_results['D_q'],
                mode='lines+markers',
                name='D(q)',
                marker=dict(size=8)
            ),
            row=1, col=1
        )
        
        # f(α) vs α
        fig.add_trace(
            go.Scatter(
                x=mf_results['alpha'],
                y=mf_results['f_alpha'],
                mode='lines+markers',
                name='f(α)',
                marker=dict(size=8)
            ),
            row=1, col=2
        )
        
        fig.update_xaxes(title_text="q", row=1, col=1)
        fig.update_yaxes(title_text="D(q)", row=1, col=1)
        fig.update_xaxes(title_text="α", row=1, col=2)
        fig.update_yaxes(title_text="f(α)", row=1, col=2)
        
        fig.update_layout(
            title="Multifractal Analysis",
            height=500,
            showlegend=False
        )
        
        return fig
    
    def plot_wavelet_scalogram(self, cwt_results: Dict,
                              title: str = "Wavelet Scalogram") -> go.Figure:
        """Visualiza el escalograma wavelet"""
        fig = go.Figure(data=go.Heatmap(
            z=np.log10(cwt_results['power'] + 1e-10),
            x=np.arange(cwt_results['power'].shape[1]),
            y=cwt_results['scales'],
            colorscale='Jet',
            colorbar=dict(title="Log Power")
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Time",
            yaxis_title="Scale",
            height=600
        )
        
        return fig

class EconophysicsAnalysis:
    """Clase principal que orquesta todo el análisis de econofísica"""
    
    def __init__(self):
        self.chaos = ChaosAnalysis()
        self.fractal = FractalAnalysis()
        self.powerlaw = PowerLawAnalysis()
        self.wavelet = WaveletAnalysis()
        self.visualization = EconophysicsVisualization()
        self.cache = data_cache
        
        logger.info("EconophysicsAnalysis inicializado con todos los módulos")
    
    def run_complete_analysis(self, data: Union[pd.Series, pd.DataFrame],
                             parallel: bool = True) -> Dict[str, Any]:
        """
        Ejecuta análisis completo de econofísica
        
        Args:
            data: Serie o DataFrame con datos
            parallel: Si ejecutar análisis en paralelo
        """
        results = {
            'timestamp': datetime.now().isoformat(),
            'chaos': {},
            'fractal': {},
            'powerlaw': {},
            'soc': {},
            'wavelet': {},
            'complexity_metrics': {}
        }
        
        # Convertir a Serie si es necesario
        if isinstance(data, pd.DataFrame):
            if 'close' in data.columns:
                series = data['close']
            elif 'adjusted_close' in data.columns:
                series = data['adjusted_close']
            else:
                series = data.iloc[:, 0]
        else:
            series = data
        
        # Calcular retornos
        returns = series.pct_change().dropna()
        
        if parallel:
            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {}
                
                # Lanzar análisis en paralelo
                futures[executor.submit(self.chaos.calculate_lyapunov_exponent, series)] = 'lyapunov'
                futures[executor.submit(self.chaos.phase_space_reconstruction, series)] = 'phase_space'
                futures[executor.submit(self.fractal.calculate_fractal_dimensions, series)] = 'fractal_dims'
                futures[executor.submit(self.fractal.multifractal_analysis, series)] = 'multifractal'
                futures[executor.submit(self.powerlaw.fit_power_law, returns)] = 'powerlaw_returns'
                futures[executor.submit(self.powerlaw.detect_self_organized_criticality, series)] = 'soc'
                futures[executor.submit(self.wavelet.continuous_wavelet_transform, series)] = 'cwt'
                
                # Recolectar resultados
                for future in as_completed(futures):
                    analysis_type = futures[future]
                    try:
                        result = future.result(timeout=60)
                        
                        if analysis_type == 'lyapunov':
                            results['chaos']['lyapunov'] = result
                        elif analysis_type == 'phase_space':
                            results['chaos']['phase_space'] = result
                        elif analysis_type == 'fractal_dims':
                            results['fractal']['dimensions'] = result
                        elif analysis_type == 'multifractal':
                            results['fractal']['multifractal'] = result
                        elif analysis_type == 'powerlaw_returns':
                            results['powerlaw']['returns'] = result
                        elif analysis_type == 'soc':
                            results['soc'] = result
                        elif analysis_type == 'cwt':
                            results['wavelet']['cwt'] = result
                            
                    except Exception as e:
                        logger.error(f"Error en {analysis_type}: {e}")
        else:
            # Ejecución secuencial
            results['chaos']['lyapunov'] = self.chaos.calculate_lyapunov_exponent(series)
            results['chaos']['phase_space'] = self.chaos.phase_space_reconstruction(series)
            results['fractal']['dimensions'] = self.fractal.calculate_fractal_dimensions(series)
            results['fractal']['multifractal'] = self.fractal.multifractal_analysis(series)
            results['powerlaw']['returns'] = self.powerlaw.fit_power_law(returns)
            results['soc'] = self.powerlaw.detect_self_organized_criticality(series)
            results['wavelet']['cwt'] = self.wavelet.continuous_wavelet_transform(series)
        
        # Calcular métricas de complejidad compuestas
        results['complexity_metrics'] = self._calculate_complexity_score(results)
        
        # Guardar en caché
        cache_key = f"econophysics_{datetime.now():%Y%m%d_%H%M}"
        self.cache.cache_analysis(cache_key, results, expiry_hours=24)
        
        return results
    
    def _calculate_complexity_score(self, results: Dict) -> Dict[str, Any]:
        """Calcula score de complejidad basado en múltiples métricas"""
        scores = {}
        
        # Score de caos (0-1)
        lyapunov = results['chaos'].get('lyapunov', {}).get('lyapunov', 0)
        scores['chaos_score'] = min(abs(lyapunov) * 10, 1.0)
        
        # Score fractal (0-1)
        fractal_dim = results['fractal'].get('dimensions', {}).get('average_dimension', 1.0)
        scores['fractal_score'] = min((fractal_dim - 1) / 0.5, 1.0)
        
        # Score multifractal (0-1)
        mf_width = results['fractal'].get('multifractal', {}).get('multifractal_width', 0)
        scores['multifractal_score'] = min(mf_width * 5, 1.0)
        
        # Score de criticalidad (0-1)
        soc_score = results['soc'].get('soc_score', 0)
        scores['criticality_score'] = soc_score
        
        # Score total de complejidad
        weights = [0.25, 0.25, 0.25, 0.25]
        total_score = sum(w * s for w, s in zip(weights, scores.values()))
        
        # Clasificación
        if total_score < 0.3:
            complexity_level = 'LOW'
            interpretation = 'Sistema simple y predecible'
        elif total_score < 0.6:
            complexity_level = 'MEDIUM'
            interpretation = 'Sistema moderadamente complejo'
        else:
            complexity_level = 'HIGH'
            interpretation = 'Sistema altamente complejo y posiblemente caótico'
        
        return {
            **scores,
            'total_complexity_score': total_score,
            'complexity_level': complexity_level,
            'interpretation': interpretation
        }
    
    def generate_trading_signals(self, analysis_results: Dict) -> List[Dict]:
        """
        Genera señales de trading basadas en análisis de econofísica
        """
        signals = []
        
        # Señal basada en caos
        if analysis_results['chaos'].get('lyapunov', {}).get('is_chaotic', False):
            predictability = analysis_results['chaos']['lyapunov'].get('predictability_horizon', 0)
            signals.append({
                'type': 'CHAOS_DETECTED',
                'action': 'REDUCE_HORIZON',
                'confidence': 0.7,
                'reason': f'Sistema caótico detectado. Horizonte de predicción: {predictability:.1f} períodos'
            })
        
        # Señal basada en SOC
        if analysis_results['soc'].get('exhibits_soc', False):
            signals.append({
                'type': 'CRITICAL_STATE',
                'action': 'PREPARE_FOR_AVALANCHE',
                'confidence': analysis_results['soc'].get('soc_score', 0),
                'reason': 'Sistema en estado crítico auto-organizado. Posibles eventos extremos'
            })
        
        # Señal basada en cola pesada
        tail_heaviness = analysis_results['powerlaw'].get('returns', {}).get('tail_heaviness', 'MEDIUM')
        if tail_heaviness == 'HEAVY':
            signals.append({
                'type': 'HEAVY_TAILS',
                'action': 'INCREASE_RISK_BUFFER',
                'confidence': 0.8,
                'reason': 'Distribución con colas pesadas. Mayor probabilidad de eventos extremos'
            })
        
        # Señal basada en multifractalidad
        if analysis_results['fractal'].get('multifractal', {}).get('is_multifractal', False):
            signals.append({
                'type': 'MULTIFRACTAL_MARKET',
                'action': 'USE_ADAPTIVE_STRATEGY',
                'confidence': 0.6,
                'reason': 'Mercado multifractal detectado. Diferentes escalas temporales activas'
            })
        
        return signals
    
    def __del__(self):
        """Limpia recursos al destruir"""
        for module in [self.chaos, self.fractal]:
            if hasattr(module, 'executor'):
                module.executor.shutdown(wait=False)

# Instancia singleton global
econophysics_analysis = EconophysicsAnalysis()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE ECONOFÍSICA ===")
    
    # Generar serie con características complejas
    np.random.seed(42)
    n_points = 2000
    
    # Serie con comportamiento caótico (mapa logístico con ruido)
    r = 3.8  # Parámetro en régimen caótico
    x = np.zeros(n_points)
    x[0] = 0.1
    
    for i in range(1, n_points):
        x[i] = r * x[i-1] * (1 - x[i-1]) + np.random.randn() * 0.01
    
    # Convertir a serie de precios
    prices = 100 * np.exp(np.cumsum(x * 0.01))
    test_series = pd.Series(prices, index=pd.date_range('2020-01-01', periods=n_points))
    
    print(f"\n📊 Serie de prueba: {len(test_series)} puntos")
    
    # Ejecutar análisis completo
    print("\n🔬 Ejecutando análisis de econofísica en paralelo...")
    results = econophysics_analysis.run_complete_analysis(test_series, parallel=True)
    
    print("\n📈 Resultados del Análisis:")
    
    print("\n🌀 Análisis de Caos:")
    lyapunov = results['chaos'].get('lyapunov', {})
    print(f"  Exponente de Lyapunov: {lyapunov.get('lyapunov', 0):.4f}")
    print(f"  Sistema caótico: {lyapunov.get('is_chaotic', False)}")
    
    print("\n🔷 Análisis Fractal:")
    fractal = results['fractal'].get('dimensions', {})
    print(f"  Dimensión fractal promedio: {fractal.get('average_dimension', 0):.3f}")
    print(f"  Complejidad: {fractal.get('complexity', 'N/A')}")
    
    print("\n📊 Ley de Potencia:")
    powerlaw = results['powerlaw'].get('returns', {})
    print(f"  Exponente α: {powerlaw.get('alpha', 0):.3f}")
    print(f"  Peso de colas: {powerlaw.get('tail_heaviness', 'N/A')}")
    
    print("\n⚡ Criticalidad Auto-Organizada:")
    soc = results['soc']
    print(f"  Score SOC: {soc.get('soc_score', 0):.3f}")
    print(f"  Exhibe SOC: {soc.get('exhibits_soc', False)}")
    
    print("\n🎯 Score de Complejidad Total:")
    complexity = results['complexity_metrics']
    print(f"  Score: {complexity['total_complexity_score']:.3f}")
    print(f"  Nivel: {complexity['complexity_level']}")
    print(f"  Interpretación: {complexity['interpretation']}")
    
    print("\n💡 Señales de Trading Generadas:")
    signals = econophysics_analysis.generate_trading_signals(results)
    for signal in signals:
        print(f"  • {signal['type']}: {signal['action']}")
        print(f"    Razón: {signal['reason']}")
    
    print("\n✅ Análisis completado exitosamente")
# config_manager.py
"""
Sistema de configuración y caché para Proyecto Quimera
Utiliza todos los núcleos de CPU disponibles para cálculos intensivos
"""

import os
import yaml
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import logging
from pathlib import Path
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
from functools import lru_cache
from dotenv import load_dotenv
import pickle
import requests
from dataclasses import dataclass
from threading import Lock
from dataclasses import asdict
from pathlib import Path

# Configurar el número de workers basado en CPUs disponibles
NUM_CORES = mp.cpu_count()
MAX_WORKERS = max(1, NUM_CORES - 1)  # Dejar un núcleo libre para el sistema

# Nueva funcion
def get_secure_api_key():
    """Obtiene la API key de forma segura."""
    # Intenta múltiples fuentes en orden de prioridad
    
    # 1. Variable de entorno
    api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
    if api_key:
        return api_key
    
    # 2. Archivo de configuración local (no commitear)
    config_file = Path.home() / '.proyecto_quimera' / 'config.json'
    if config_file.exists():
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
                if 'api_key' in config:
                    return config['api_key']
        except Exception as e:
            logging.warning(f"Error leyendo config file: {e}")
    
    # 3. Prompt interactivo (solo si no hay otras opciones)
    return None

# Configuración de logging profesional
def setup_logging(log_level="INFO"):
    """Configura el sistema de logging con rotación de archivos"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(log_dir / f'quimera_{datetime.now():%Y%m%d}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

@dataclass
class TradingConfig:
    """Configuración de trading ampliada y detallada."""
    # General y Portfolio
    initial_capital: float = 100000.0
    portfolio_tickers: List[str] = None
    interval_minutes: int = 360 
    market_proxy: str = 'SPY'


    # Gestión de Riesgo (mapeado a RiskLimits)
    max_position_exposure: float = 0.25
    max_portfolio_var: float = 0.05
    max_drawdown: float = 0.15
    stop_loss: float = 0.05
    take_profit: float = 0.15
    max_leverage: float = 2.0
    daily_loss_limit: float = 0.02
    weekly_loss_limit: float = 0.05
    monthly_loss_limit: float = 0.10

    # Parámetros de Estrategias Específicas
    mean_reversion_zscore: float = 2.0
    mean_reversion_window: int = 20
    momentum_window: int = 20
    momentum_use_lstm: bool = True
    network_correlation_threshold: float = 0.6
    
    # Rendimiento y Datos
    use_multiprocessing: bool = True
    cache_expiry_days: int = 1
    max_api_calls_per_minute: int = 25 # Ajustado a un valor más realista para planes premium

    def __post_init__(self):
        if self.portfolio_tickers is None:
            self.portfolio_tickers = ['AAPL', 'MSFT', 'NVDA', 'GOOG', 'TSLA', 'AMZN', 'META']

class ConfigManager:
    """Gestor centralizado de configuración"""
    
    _instance = None
    _lock = Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not hasattr(self, 'initialized'):
            self.initialized = True
            self.config_path = Path("config")
            self.config_path.mkdir(exist_ok=True)
            
            # Cargar variables de entorno
            load_dotenv()
            
            # Cargar configuración
            self.config = self._load_config()
            self.api_key = self._get_api_key()
            if not self.api_key:
                logging.warning("No se encontró API key configurada")
            self.num_cores = mp.cpu_count()
            logger.info(f"ConfigManager inicializado con {self.num_cores} núcleos de CPU disponibles")
    
    def _get_api_key(self) -> str:
        """Obtiene la API key de forma segura"""
        api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        if not api_key:
            raise ValueError("API Key no encontrada. Por favor configura ALPHA_VANTAGE_API_KEY en el archivo .env")
        return api_key

    def update_config(self, **kwargs):
            """Actualiza la configuración dinámicamente"""
            try:
                # Actualizar valores
                for key, value in kwargs.items():
                    if hasattr(self.config, key):
                        setattr(self.config, key, value)
                        logger.info(f"Configuración actualizada: {key} = {value}")
                    else:
                        logger.warning(f"Parámetro desconocido: {key}")
                
                # Guardar cambios
                self._save_config(self.config)
                
                # Si se cambió el capital inicial, redistribuir posiciones
                if 'initial_capital' in kwargs:
                    self._redistribute_positions()
                
                return True
            except Exception as e:
                logger.error(f"Error actualizando configuración: {e}")
                return False
    
    def _redistribute_positions(self):
        """Redistribuye las posiciones basado en el nuevo capital inicial"""
        if self.config.portfolio_tickers:
            position_size = self.config.initial_capital / len(self.config.portfolio_tickers)
            self.config.positions = {
                ticker: position_size 
                for ticker in self.config.portfolio_tickers
            }
            logger.info(f"Posiciones redistribuidas: {position_size:.2f} por ticker")
    
    def get_config_as_dict(self) -> dict:
        """Retorna la configuración como diccionario"""
        return {
            k: v for k, v in self.config.__dict__.items() 
            if not k.startswith('_')
        }

    
    def _load_config(self) -> TradingConfig:
        """Carga la configuración desde archivo YAML o usa valores por defecto"""
        config_file = self.config_path / "settings.yaml"
        
        if config_file.exists():
            with open(config_file, 'r') as f:
                data = yaml.safe_load(f)
                return TradingConfig(**data)
        else:
            # Crear archivo de configuración por defecto
            default_config = TradingConfig()
            self._save_config(default_config)
            return default_config
    
    def _save_config(self, config: TradingConfig):
        """Guarda la configuración en archivo YAML"""
        config_file = self.config_path / "settings.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(asdict(config), f, default_flow_style=False)
        logger.info(f"Configuración guardada en {config_file}")

    def update_config(self, **kwargs) -> bool:
        """Actualiza la configuración dinámicamente y la guarda."""
        try:
            for key, value in kwargs.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
                else:
                    logger.warning(f"Intento de actualizar parámetro desconocido: {key}")
            self._save_config(self.config)
            logger.info("Configuración actualizada y guardada exitosamente.")
            return True
        except Exception as e:
            logger.error(f"Error al guardar la configuración: {e}")
            return False

    def get_config_as_dict(self) -> dict:
        """Retorna la configuración actual como un diccionario."""
        return asdict(self.config)


class DataCache:
    """Sistema de caché SQLite con paralelización para operaciones intensivas"""
    
    def __init__(self, db_path: str = "data/market_data.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(exist_ok=True)
        self._init_database()
        self.config = ConfigManager().config
        
        # Pool de workers para operaciones paralelas
        self.thread_pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        self.process_pool = ProcessPoolExecutor(max_workers=MAX_WORKERS)
        
        logger.info(f"DataCache inicializado con {MAX_WORKERS} workers paralelos")
    
    def _init_database(self):
        """Inicializa la estructura de la base de datos"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS price_data (
                    symbol TEXT,
                    date TEXT,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    adjusted_close REAL,
                    volume INTEGER,
                    created_at TEXT,
                    PRIMARY KEY (symbol, date)
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS analysis_cache (
                    cache_key TEXT PRIMARY KEY,
                    data BLOB,
                    created_at TEXT,
                    expires_at TEXT
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS api_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    endpoint TEXT,
                    symbol TEXT
                )
            ''')
            
            # Índices para mejorar rendimiento
            conn.execute('CREATE INDEX IF NOT EXISTS idx_symbol_date ON price_data(symbol, date)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_cache_expires ON analysis_cache(expires_at)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_api_timestamp ON api_calls(timestamp)')
            
            conn.commit()
    
    def get_price_data(self, symbol: str, start_date: str = None, end_date: str = None) -> Optional[pd.DataFrame]:
        """Obtiene datos de precios del caché"""
        query = "SELECT * FROM price_data WHERE symbol = ?"
        params = [symbol]
        
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
            
        query += " ORDER BY date"
        
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)
            
        if df.empty:
            return None
            
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        return df
    
    def save_price_data(self, symbol: str, df: pd.DataFrame):
        """Guarda datos de precios en el caché"""
        df_to_save = df.copy()
        df_to_save['symbol'] = symbol
        df_to_save['created_at'] = datetime.now().isoformat()
        df_to_save.reset_index(inplace=True)
        
        if 'index' in df_to_save.columns and 'date' not in df_to_save.columns:
            df_to_save.rename(columns={'index': 'date'}, inplace=True)
        elif df_to_save.index.name and 'date' not in df_to_save.columns:
            df_to_save.rename(columns={df_to_save.index.name: 'date'}, inplace=True)
        
        with sqlite3.connect(self.db_path) as conn:
            df_to_save.to_sql('price_data', conn, if_exists='replace', index=False)
        
        logger.debug(f"Datos guardados en caché para {symbol}: {len(df_to_save)} registros")
    
    def get_or_fetch(self, symbol: str, fetcher_func, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """Obtiene datos del caché o los descarga si es necesario"""
        if not force_refresh:
            # Intentar obtener del caché primero
            cached_data = self.get_price_data(symbol)
            
            if cached_data is not None:
                # Verificar si los datos son recientes
                last_date = cached_data.index[-1]
                if (datetime.now() - last_date).days <= self.config.cache_expiry_days:
                    logger.info(f"Usando datos en caché para {symbol}")
                    return cached_data
        
        # Verificar límite de rate antes de hacer llamada a API
        if self._check_rate_limit():
            logger.info(f"Descargando datos nuevos para {symbol}")
            fresh_data = fetcher_func(symbol)
            
            if fresh_data is not None:
                self.save_price_data(symbol, fresh_data)
                self._log_api_call('price_data', symbol)
                return fresh_data
        else:
            logger.warning(f"Límite de API alcanzado. Usando datos en caché para {symbol}")
            return self.get_price_data(symbol)
        
        return None
    
    def _check_rate_limit(self) -> bool:
        """Verifica si podemos hacer otra llamada a la API"""
        one_minute_ago = (datetime.now() - timedelta(minutes=1)).isoformat()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT COUNT(*) FROM api_calls WHERE timestamp > ?",
                (one_minute_ago,)
            )
            count = cursor.fetchone()[0]
        
        return count < self.config.max_api_calls_per_minute
    
    def _log_api_call(self, endpoint: str, symbol: str):
        """Registra una llamada a la API"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO api_calls (timestamp, endpoint, symbol) VALUES (?, ?, ?)",
                (datetime.now().isoformat(), endpoint, symbol)
            )
            conn.commit()
    
    def cache_analysis(self, key: str, data: Any, expiry_hours: int = 24):
        """Cachea resultados de análisis complejos"""
        cache_key = hashlib.md5(key.encode()).hexdigest()
        expires_at = (datetime.now() + timedelta(hours=expiry_hours)).isoformat()
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO analysis_cache (cache_key, data, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (cache_key, pickle.dumps(data), datetime.now().isoformat(), expires_at)
            )
            conn.commit()
    
    def get_cached_analysis(self, key: str) -> Optional[Any]:
        """Obtiene análisis cacheado si no ha expirado"""
        cache_key = hashlib.md5(key.encode()).hexdigest()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT data FROM analysis_cache WHERE cache_key = ? AND expires_at > ?",
                (cache_key, datetime.now().isoformat())
            )
            result = cursor.fetchone()
        
        if result:
            return pickle.loads(result[0])
        return None
    
    def parallel_process_batch(self, symbols: List[str], process_func, use_processes: bool = True):
        """Procesa un batch de símbolos en paralelo usando todos los núcleos de CPU"""
        logger.info(f"Procesando {len(symbols)} símbolos en paralelo con {MAX_WORKERS} workers")
        
        executor = self.process_pool if use_processes else self.thread_pool
        
        # Dividir trabajo entre workers
        futures = []
        for symbol in symbols:
            future = executor.submit(process_func, symbol)
            futures.append((symbol, future))
        
        # Recolectar resultados
        results = {}
        for symbol, future in futures:
            try:
                results[symbol] = future.result(timeout=30)
            except Exception as e:
                logger.error(f"Error procesando {symbol}: {e}")
                results[symbol] = None
        
        return results
    
    def cleanup_old_data(self, days_to_keep: int = 30):
        """Limpia datos antiguos del caché"""
        cutoff_date = (datetime.now() - timedelta(days=days_to_keep)).isoformat()
        
        with sqlite3.connect(self.db_path) as conn:
            # Limpiar caché de análisis expirado
            conn.execute("DELETE FROM analysis_cache WHERE expires_at < ?", (cutoff_date,))
            
            # Limpiar logs de API antiguos
            conn.execute("DELETE FROM api_calls WHERE timestamp < ?", (cutoff_date,))
            
            conn.commit()
        
        logger.info(f"Limpieza de caché completada. Datos anteriores a {cutoff_date} eliminados")
    
    def __del__(self):
        """Limpia los pools de workers al destruir el objeto"""
        if hasattr(self, 'thread_pool'):
            self.thread_pool.shutdown(wait=False)
        if hasattr(self, 'process_pool'):
            self.process_pool.shutdown(wait=False)

# Singleton para uso global
config_manager = ConfigManager()
data_cache = DataCache()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE CONFIGURACIÓN Y CACHÉ ===")
    logger.info(f"API Key configurada: {'✓' if config_manager.api_key else '✗'}")
    logger.info(f"Portfolio: {config_manager.config.portfolio_tickers}")
    logger.info(f"CPUs disponibles: {NUM_CORES}")
    logger.info(f"Workers paralelos: {MAX_WORKERS}")
    
    # Test de caché
    test_data = pd.DataFrame({
        'adjusted_close': [100, 101, 102],
        'volume': [1000, 1100, 1200]
    }, index=pd.date_range('2024-01-01', periods=3))
    
    data_cache.save_price_data('TEST', test_data)
    retrieved = data_cache.get_price_data('TEST')
    logger.info(f"Test de caché: {'✓' if retrieved is not None else '✗'}")

# --- GESTIÓN CENTRALIZADA DE WORKERS ---
# Se crean una sola vez y se importan en los demás módulos.
# Esto previene la sobrecarga del sistema al crear cientos de procesos.
try:
    # 'spawn' es más seguro y compatible con todas las plataformas (incluido Windows)
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    # El método de inicio puede que ya esté fijado, lo cual está bien.
    pass

# Límite manual y conservador para los workers
MAX_WORKERS_CENTRAL = 4 

shared_process_pool = ProcessPoolExecutor(max_workers=MAX_WORKERS_CENTRAL)
shared_thread_pool = ThreadPoolExecutor(max_workers=MAX_WORKERS_CENTRAL * 2)

def cleanup_shared_pools():
    """Función para cerrar los pools de forma segura al apagar la app."""
    logger.info("Cerrando pools de workers compartidos...")
    shared_process_pool.shutdown(wait=True)
    shared_thread_pool.shutdown(wait=True)
    logger.info("Pools cerrados correctamente.")

import atexit
# atexit se asegura de que la función cleanup_shared_pools se ejecute
# automáticamente cuando el programa termine.
atexit.register(cleanup_shared_pools)

# src/backtesting/engine.py
"""
Motor de backtesting avanzado para estrategias de trading
Soporta walk-forward analysis, optimización genética y backtesting paralelo
Utiliza todos los núcleos de CPU para simulaciones masivas
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
import warnings
import pickle
import json

# Optimización y genética
from deap import base, creator, tools, algorithms
import optuna
from scipy import stats
from scipy.optimize import differential_evolution

# Visualización
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

# Performance metrics
from empyrical import (
    annual_return, annual_volatility, sharpe_ratio, calmar_ratio,
    sortino_ratio, omega_ratio, max_drawdown, value_at_risk,
    conditional_value_at_risk, tail_ratio, up_down_capture
)

# Machine Learning
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb

# Cálculos paralelos
import numba
from numba import jit, prange

# Importar módulos del sistema
from src.core.config_manager import config_manager, data_cache, shared_process_pool
from src.strategies.base import BaseStrategy, TradingSignal, SignalType
from src.risk.manager import risk_manager, Position

# Configuración
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')



@dataclass
class BacktestConfig:
    """Configuración para backtesting"""
    initial_capital: float = 100000
    commission: float = 0.001  # 0.1%
    slippage: float = 0.0005  # 0.05%
    risk_free_rate: float = 0.02  # 2% anual
    benchmark: str = 'SPY'
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    frequency: str = 'daily'  # 'daily', 'hourly', 'minute'
    use_leverage: bool = False
    max_leverage: float = 2.0
    margin_rate: float = 0.05  # 5% anual para margen
    short_selling: bool = True
    rebalance_frequency: str = 'monthly'  # 'daily', 'weekly', 'monthly', 'quarterly'
    risk_management: bool = True
    position_sizing_method: str = 'kelly'  # 'fixed', 'kelly', 'risk_parity', 'equal'
    max_positions: int = 20
    min_holding_period: int = 1  # días
    
    def to_dict(self) -> Dict:
        return {
            'initial_capital': self.initial_capital,
            'commission': self.commission,
            'slippage': self.slippage,
            'risk_free_rate': self.risk_free_rate,
            'benchmark': self.benchmark,
            'frequency': self.frequency,
            'use_leverage': self.use_leverage,
            'max_leverage': self.max_leverage,
            'short_selling': self.short_selling,
            'rebalance_frequency': self.rebalance_frequency,
            'position_sizing_method': self.position_sizing_method,
            'max_positions': self.max_positions
        }

@dataclass
class BacktestResults:
    """Resultados del backtesting"""
    # Series temporales
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    
    # Métricas de performance
    total_return: float
    annual_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    
    # Métricas de trading
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    expectancy: float
    
    # Métricas avanzadas
    omega_ratio: float
    tail_ratio: float
    capture_ratio_up: float
    capture_ratio_down: float
    information_ratio: float
    alpha: float
    beta: float
    
    # Costos
    total_commission: float
    total_slippage: float
    
    # Metadata
    config: BacktestConfig
    strategy_params: Dict[str, Any]
    execution_time: float

# Funciones optimizadas con Numba
@jit(nopython=True, parallel=True, cache=True)
def calculate_returns_vectorized(prices: np.ndarray, positions: np.ndarray,
                                commission: float, slippage: float) -> np.ndarray:
    """Calcula retornos vectorizados con costos de transacción"""
    n_periods = len(prices) - 1
    n_assets = prices.shape[1] if len(prices.shape) > 1 else 1
    
    returns = np.zeros(n_periods)
    
    for t in prange(n_periods):
        portfolio_value = 0
        costs = 0
        
        for asset in range(n_assets):
            if len(prices.shape) > 1:
                price_change = prices[t + 1, asset] / prices[t, asset] - 1
                position = positions[t, asset] if len(positions.shape) > 1 else positions[t]
            else:
                price_change = prices[t + 1] / prices[t] - 1
                position = positions[t]
            
            # Calcular retorno
            asset_return = position * price_change
            
            # Calcular costos si hay cambio de posición
            if t > 0:
                if len(positions.shape) > 1:
                    position_change = abs(positions[t, asset] - positions[t-1, asset])
                else:
                    position_change = abs(positions[t] - positions[t-1])
                
                costs += position_change * (commission + slippage)
            
            portfolio_value += asset_return
        
        returns[t] = portfolio_value - costs
    
    return returns

@jit(nopython=True, cache=True)
def calculate_sharpe_parallel(returns: np.ndarray, risk_free_rate: float) -> float:
    """Calcula Sharpe Ratio de forma eficiente"""
    excess_returns = returns - risk_free_rate / 252
    
    if len(excess_returns) == 0:
        return 0.0
    
    mean_excess = np.mean(excess_returns)
    std_returns = np.std(returns)
    
    if std_returns == 0:
        return 0.0
    
    return mean_excess / std_returns * np.sqrt(252)

class BacktestEngine:
    """Motor principal de backtesting"""
    
    def __init__(self, config: BacktestConfig = None):
        self.config = config or BacktestConfig()
        self.cache = data_cache
        self.executor = shared_process_pool
        logger.info(f"BacktestEngine inicializado con pool de workers compartido.")   
        
        # Estado del backtest
        self.current_positions = {}
        self.cash = self.config.initial_capital
        self.equity_curve = []
        self.trades_log = []
        self.positions_history = []

    
    def run_backtest(self, strategy: BaseStrategy,
                     data: Dict[str, pd.DataFrame],
                     config: BacktestConfig = None) -> BacktestResults:
        """
        Ejecuta backtest de una estrategia
        
        Args:
            strategy: Estrategia a testear
            data: Datos históricos por símbolo
            config: Configuración del backtest
        
        Returns:
            Resultados del backtest
        """
        if config:
            self.config = config
        
        start_time = datetime.now()
        
        # Resetear estado
        self._reset_state()
        
        # Obtener fechas únicas ordenadas
        all_dates = sorted(set(date for df in data.values() for date in df.index))
        
        # Filtrar por fechas si se especifican
        if self.config.start_date:
            all_dates = [d for d in all_dates if d >= self.config.start_date]
        if self.config.end_date:
            all_dates = [d for d in all_dates if d <= self.config.end_date]
        
        # Ejecutar simulación
        logger.info(f"Ejecutando backtest de {all_dates[0]} a {all_dates[-1]}")
        
        for i, current_date in enumerate(all_dates):
            # Obtener datos hasta la fecha actual
            current_data = self._get_data_until_date(data, current_date)
            
            # Actualizar precios de posiciones
            self._update_positions(current_data, current_date)
            
            # Generar señales
            if i % self._get_rebalance_frequency_days() == 0:
                signals = strategy.generate_signals(current_data)
                
                # Ejecutar señales
                self._execute_signals(signals, current_data, current_date)
            
            # Registrar estado del portfolio
            portfolio_value = self._calculate_portfolio_value(current_data, current_date)
            self.equity_curve.append({
                'date': current_date,
                'value': portfolio_value,
                'cash': self.cash,
                'positions_value': portfolio_value - self.cash
            })
            
            # Guardar historial de posiciones
            self.positions_history.append({
                'date': current_date,
                'positions': self.current_positions.copy()
            })
        
        # Calcular métricas finales
        results = self._calculate_metrics(data)
        
        # Tiempo de ejecución
        execution_time = (datetime.now() - start_time).total_seconds()
        results.execution_time = execution_time
        
        logger.info(f"Backtest completado en {execution_time:.2f} segundos")
        
        return results
    
    def _reset_state(self):
        """Resetea el estado del backtest"""
        self.current_positions = {}
        self.cash = self.config.initial_capital
        self.equity_curve = []
        self.trades_log = []
        self.positions_history = []
    
    def _get_data_until_date(self, data: Dict[str, pd.DataFrame], 
                            date: datetime) -> Dict[str, pd.DataFrame]:
        """Obtiene datos hasta una fecha específica"""
        result = {}
        for symbol, df in data.items():
            mask = df.index <= date
            if mask.any():
                result[symbol] = df[mask]
        return result
    
    def _update_positions(self, data: Dict[str, pd.DataFrame], date: datetime):
        """Actualiza precios actuales de las posiciones"""
        for symbol, position in self.current_positions.items():
            if symbol in data and not data[symbol].empty:
                position['current_price'] = data[symbol]['close'].iloc[-1]
                position['unrealized_pnl'] = (
                    (position['current_price'] - position['avg_price']) * 
                    position['quantity']
                )
    
    def _execute_signals(self, signals: List[TradingSignal],
                        data: Dict[str, pd.DataFrame],
                        date: datetime):
        """Ejecuta las señales de trading"""
        for signal in signals:
            if signal.symbol not in data:
                continue
            
            current_price = data[signal.symbol]['close'].iloc[-1]
            
            # Validar con gestión de riesgo
            if self.config.risk_management:
                positions_list = [
                    Position(
                        symbol=sym,
                        quantity=pos['quantity'],
                        entry_price=pos['avg_price'],
                        current_price=pos['current_price'],
                        entry_time=pos['entry_time'],
                        position_type='long' if pos['quantity'] > 0 else 'short',
                        stop_loss=signal.stop_loss,
                        take_profit=signal.take_profit
                    )
                    for sym, pos in self.current_positions.items()
                ]
                
                approved, reason = risk_manager.validate_signal(
                    signal,
                    positions_list,
                    data,
                    self._calculate_portfolio_value(data, date)
                )
                
                if not approved:
                    logger.debug(f"Señal rechazada para {signal.symbol}: {reason}")
                    continue
            
            # Calcular tamaño de posición
            position_size = self._calculate_position_size(
                signal, 
                current_price,
                self._calculate_portfolio_value(data, date)
            )
            
            if position_size == 0:
                continue
            
            # Calcular costos
            commission_cost = position_size * self.config.commission
            slippage_cost = position_size * self.config.slippage
            total_cost = commission_cost + slippage_cost
            
            # Verificar si tenemos suficiente cash
            if self.cash < position_size + total_cost:
                continue
            
            # Ejecutar trade
            quantity = position_size / current_price
            
            if signal.signal_type in [SignalType.LONG, SignalType.STRONG_LONG]:
                self._open_position(signal.symbol, quantity, current_price, date, 'long')
            elif signal.signal_type in [SignalType.SHORT, SignalType.STRONG_SHORT]:
                if self.config.short_selling:
                    self._open_position(signal.symbol, -quantity, current_price, date, 'short')
            
            # Registrar trade
            self.trades_log.append({
                'date': date,
                'symbol': signal.symbol,
                'action': 'BUY' if quantity > 0 else 'SELL',
                'quantity': abs(quantity),
                'price': current_price,
                'commission': commission_cost,
                'slippage': slippage_cost,
                'signal_type': signal.signal_type.name,
                'confidence': signal.confidence
            })
            
            # Actualizar cash
            self.cash -= position_size + total_cost
    
    def _open_position(self, symbol: str, quantity: float, 
                      price: float, date: datetime, position_type: str):
        """Abre o modifica una posición"""
        if symbol in self.current_positions:
            # Actualizar posición existente
            pos = self.current_positions[symbol]
            total_quantity = pos['quantity'] + quantity
            
            if total_quantity == 0:
                # Cerrar posición
                del self.current_positions[symbol]
            else:
                # Actualizar precio promedio
                total_value = pos['quantity'] * pos['avg_price'] + quantity * price
                pos['quantity'] = total_quantity
                pos['avg_price'] = total_value / total_quantity
                pos['current_price'] = price
        else:
            # Nueva posición
            self.current_positions[symbol] = {
                'quantity': quantity,
                'avg_price': price,
                'current_price': price,
                'entry_time': date,
                'position_type': position_type,
                'unrealized_pnl': 0
            }
    
    def _calculate_position_size(self, signal: TradingSignal,
                                price: float,
                                portfolio_value: float) -> float:
        """Calcula el tamaño de posición según el método configurado"""
        if self.config.position_sizing_method == 'fixed':
            return min(signal.position_size * portfolio_value, self.cash * 0.95)
        
        elif self.config.position_sizing_method == 'kelly':
            # Kelly Criterion simplificado
            win_prob = signal.confidence
            win_loss_ratio = abs(signal.take_profit / signal.stop_loss) if signal.stop_loss != 0 else 2
            
            kelly_fraction = (win_prob * win_loss_ratio - (1 - win_prob)) / win_loss_ratio
            kelly_fraction = max(0, min(kelly_fraction * 0.25, 0.25))  # Kelly conservador
            
            return min(kelly_fraction * portfolio_value, self.cash * 0.95)
        
        elif self.config.position_sizing_method == 'risk_parity':
            # Tamaño basado en volatilidad inversa
            n_positions = len(self.current_positions) + 1
            target_risk = 0.02  # 2% de riesgo por posición
            
            # Estimar volatilidad (simplificado)
            position_vol = abs(signal.predicted_return) * 2
            
            if position_vol > 0:
                size = (target_risk / position_vol) * portfolio_value / n_positions
            else:
                size = portfolio_value / n_positions
            
            return min(size, self.cash * 0.95)
        
        else:  # equal
            n_positions = min(len(self.current_positions) + 1, self.config.max_positions)
            return min(portfolio_value / n_positions, self.cash * 0.95)
    
    def _calculate_portfolio_value(self, data: Dict[str, pd.DataFrame],
                                  date: datetime) -> float:
        """Calcula el valor total del portfolio"""
        positions_value = 0
        
        for symbol, position in self.current_positions.items():
            if symbol in data and not data[symbol].empty:
                current_price = data[symbol]['close'].iloc[-1]
                positions_value += position['quantity'] * current_price
        
        return self.cash + positions_value
    
    def _get_rebalance_frequency_days(self) -> int:
        """Convierte frecuencia de rebalanceo a días"""
        freq_map = {
            'daily': 1,
            'weekly': 5,
            'monthly': 21,
            'quarterly': 63
        }
        return freq_map.get(self.config.rebalance_frequency, 21)
    
    def _calculate_metrics(self, data: Dict[str, pd.DataFrame]) -> BacktestResults:
        """Calcula todas las métricas del backtest"""
        # Convertir equity curve a Series
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('date', inplace=True)
        equity_series = equity_df['value']
        
        # Calcular retornos
        returns = equity_series.pct_change().dropna()
        
        # Obtener benchmark si está disponible
        benchmark_returns = None
        if self.config.benchmark in data:
            benchmark_prices = data[self.config.benchmark]['close']
            benchmark_returns = benchmark_prices.pct_change().dropna()
            
            # Alinear con retornos del portfolio
            aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
            returns = aligned.iloc[:, 0]
            benchmark_returns = aligned.iloc[:, 1]
        
        # Métricas básicas
        total_return = (equity_series.iloc[-1] / equity_series.iloc[0]) - 1
        
        # Usar empyrical para métricas avanzadas
        annual_ret = annual_return(returns)
        volatility = annual_volatility(returns)
        sharpe = sharpe_ratio(returns, risk_free=self.config.risk_free_rate)
        sortino = sortino_ratio(returns, required_return=0)
        calmar = calmar_ratio(returns)
        max_dd = max_drawdown(returns)
        var_95 = value_at_risk(returns, cutoff=0.05)
        cvar_95 = conditional_value_at_risk(returns, cutoff=0.05)
        omega = omega_ratio(returns, required_return=0)
        tail = tail_ratio(returns)
        
        # Métricas vs benchmark
        if benchmark_returns is not None:
            capture_up, capture_down = up_down_capture(returns, benchmark_returns)
            
            # Alpha y Beta
            covariance = np.cov(returns, benchmark_returns)
            beta = covariance[0, 1] / covariance[1, 1] if covariance[1, 1] != 0 else 0
            alpha = annual_ret - (self.config.risk_free_rate + beta * (annual_return(benchmark_returns) - self.config.risk_free_rate))
            
            # Information Ratio
            tracking_error = np.std(returns - benchmark_returns) * np.sqrt(252)
            info_ratio = (annual_ret - annual_return(benchmark_returns)) / tracking_error if tracking_error > 0 else 0
        else:
            capture_up = capture_down = alpha = beta = info_ratio = 0
        
        # Métricas de trading
        trades_df = pd.DataFrame(self.trades_log)
        if not trades_df.empty:
            # Calcular P&L por trade
            trades_pnl = []
            for i in range(1, len(trades_df)):
                if trades_df.iloc[i]['symbol'] == trades_df.iloc[i-1]['symbol']:
                    if trades_df.iloc[i]['action'] != trades_df.iloc[i-1]['action']:
                        pnl = (trades_df.iloc[i]['price'] - trades_df.iloc[i-1]['price']) * trades_df.iloc[i-1]['quantity']
                        if trades_df.iloc[i-1]['action'] == 'SELL':
                            pnl = -pnl
                        trades_pnl.append(pnl)
            
            if trades_pnl:
                winning_trades = [p for p in trades_pnl if p > 0]
                losing_trades = [p for p in trades_pnl if p < 0]
                
                win_rate = len(winning_trades) / len(trades_pnl) if trades_pnl else 0
                avg_win = np.mean(winning_trades) if winning_trades else 0
                avg_loss = abs(np.mean(losing_trades)) if losing_trades else 0
                profit_factor = sum(winning_trades) / abs(sum(losing_trades)) if losing_trades else 0
                expectancy = np.mean(trades_pnl) if trades_pnl else 0
            else:
                win_rate = avg_win = avg_loss = profit_factor = expectancy = 0
                winning_trades = losing_trades = []
        else:
            win_rate = avg_win = avg_loss = profit_factor = expectancy = 0
            winning_trades = losing_trades = []
        
        # Calcular costos totales
        total_commission = trades_df['commission'].sum() if not trades_df.empty else 0
        total_slippage = trades_df['slippage'].sum() if not trades_df.empty else 0
        
        # Crear DataFrame de posiciones
        positions_df = pd.DataFrame(self.positions_history)
        
        return BacktestResults(
            equity_curve=equity_series,
            returns=returns,
            positions=positions_df,
            trades=trades_df,
            total_return=total_return,
            annual_return=annual_ret,
            volatility=volatility,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_drawdown=max_dd,
            var_95=var_95,
            cvar_95=cvar_95,
            total_trades=len(trades_df),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            expectancy=expectancy,
            omega_ratio=omega,
            tail_ratio=tail,
            capture_ratio_up=capture_up,
            capture_ratio_down=capture_down,
            information_ratio=info_ratio,
            alpha=alpha,
            beta=beta,
            total_commission=total_commission,
            total_slippage=total_slippage,
            config=self.config,
            strategy_params={},
            execution_time=0
        )
    
    def run_walk_forward_analysis(self, strategy: BaseStrategy,
                                 data: Dict[str, pd.DataFrame],
                                 window_size: int = 252,
                                 step_size: int = 21,
                                 optimization_period: int = 504) -> List[BacktestResults]:
        """
        Ejecuta Walk-Forward Analysis
        
        Args:
            strategy: Estrategia a optimizar
            data: Datos históricos
            window_size: Tamaño de ventana de test
            step_size: Paso entre ventanas
            optimization_period: Período de optimización
        
        Returns:
            Lista de resultados por ventana
        """
        results = []
        
        # Obtener todas las fechas
        all_dates = sorted(set(date for df in data.values() for date in df.index))
        
        # Iterar por ventanas
        for i in range(optimization_period, len(all_dates) - window_size, step_size):
            # Período de optimización
            opt_start = all_dates[i - optimization_period]
            opt_end = all_dates[i]
            
            # Período de test
            test_start = all_dates[i]
            test_end = all_dates[min(i + window_size, len(all_dates) - 1)]
            
            logger.info(f"Walk-Forward: Optimización {opt_start} a {opt_end}, Test {test_start} a {test_end}")
            
            # Datos de optimización
            opt_data = {}
            for symbol, df in data.items():
                mask = (df.index >= opt_start) & (df.index <= opt_end)
                if mask.any():
                    opt_data[symbol] = df[mask]
            
            # Optimizar estrategia
            strategy.train_models(opt_data)
            best_params = strategy.optimize_hyperparameters(opt_data, n_trials=20)
            
            # Datos de test
            test_data = {}
            for symbol, df in data.items():
                mask = (df.index >= test_start) & (df.index <= test_end)
                if mask.any():
                    test_data[symbol] = df[mask]
            
            # Ejecutar backtest con parámetros optimizados
            config = BacktestConfig(
                start_date=test_start,
                end_date=test_end
            )
            
            result = self.run_backtest(strategy, test_data, config)
            result.strategy_params = best_params
            results.append(result)
        
        return results
    
    def run_monte_carlo_simulation(self, strategy: BaseStrategy,
                                  data: Dict[str, pd.DataFrame],
                                  n_simulations: int = 1000,
                                  confidence_level: float = 0.95) -> Dict[str, Any]:
        """
        Ejecuta simulación Monte Carlo del backtest
        
        Args:
            strategy: Estrategia a simular
            data: Datos históricos
            n_simulations: Número de simulaciones
            confidence_level: Nivel de confianza para intervalos
        
        Returns:
            Estadísticas de la simulación
        """
        logger.info(f"Ejecutando {n_simulations} simulaciones Monte Carlo...")
        
        # Ejecutar simulaciones en paralelo
        simulation_results = []
        
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = []
            
            for sim in range(n_simulations):
                # Resamplear datos con reemplazo
                resampled_data = self._resample_data(data)
                
                future = executor.submit(
                    self._run_single_simulation,
                    strategy, resampled_data, sim
                )
                futures.append(future)
            
            # Recolectar resultados
            for future in as_completed(futures):
                try:
                    result = future.result(timeout=60)
                    simulation_results.append(result)
                except Exception as e:
                    logger.error(f"Error en simulación: {e}")
        
        # Analizar resultados
        returns_array = np.array([r['total_return'] for r in simulation_results])
        sharpe_array = np.array([r['sharpe_ratio'] for r in simulation_results])
        drawdown_array = np.array([r['max_drawdown'] for r in simulation_results])
        
        # Calcular estadísticas
        confidence_interval = (1 - confidence_level) / 2
        
        stats = {
            'n_simulations': n_simulations,
            'returns': {
                'mean': np.mean(returns_array),
                'std': np.std(returns_array),
                'min': np.min(returns_array),
                'max': np.max(returns_array),
                'percentile_5': np.percentile(returns_array, 5),
                'percentile_95': np.percentile(returns_array, 95),
                'confidence_interval': (
                    np.percentile(returns_array, confidence_interval * 100),
                    np.percentile(returns_array, (1 - confidence_interval) * 100)
                )
            },
            'sharpe_ratio': {
                'mean': np.mean(sharpe_array),
                'std': np.std(sharpe_array),
                'min': np.min(sharpe_array),
                'max': np.max(sharpe_array),
                'percentile_5': np.percentile(sharpe_array, 5),
                'percentile_95': np.percentile(sharpe_array, 95)
            },
            'max_drawdown': {
                'mean': np.mean(drawdown_array),
                'std': np.std(drawdown_array),
                'min': np.min(drawdown_array),
                'max': np.max(drawdown_array),
                'percentile_5': np.percentile(drawdown_array, 5),
                'percentile_95': np.percentile(drawdown_array, 95)
            },
            'probability_of_profit': np.mean(returns_array > 0),
            'expected_return': np.mean(returns_array),
            'value_at_risk_95': np.percentile(returns_array, 5),
            'conditional_value_at_risk_95': np.mean(returns_array[returns_array <= np.percentile(returns_array, 5)])
        }
        
        return stats
    
    def _resample_data(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Resamplea datos con reemplazo para Monte Carlo"""
        resampled = {}
        
        for symbol, df in data.items():
            # Resamplear retornos
            returns = df['close'].pct_change().dropna()
            resampled_returns = np.random.choice(returns, size=len(returns), replace=True)
            
            # Reconstruir precios
            prices = [df['close'].iloc[0]]
            for ret in resampled_returns:
                prices.append(prices[-1] * (1 + ret))
            
            # Crear nuevo DataFrame
            new_df = df.copy()
            new_df['close'] = prices[:len(df)]
            new_df['adjusted_close'] = new_df['close']
            
            # Recalcular otros campos si existen
            if 'high' in new_df.columns:
                new_df['high'] = new_df['close'] * (1 + abs(np.random.randn(len(new_df)) * 0.01))
            if 'low' in new_df.columns:
                new_df['low'] = new_df['close'] * (1 - abs(np.random.randn(len(new_df)) * 0.01))
            
            resampled[symbol] = new_df
        
        return resampled
    
    def _run_single_simulation(self, strategy: BaseStrategy,
                              data: Dict[str, pd.DataFrame],
                              sim_id: int) -> Dict[str, float]:
        """Ejecuta una simulación individual"""
        try:
            result = self.run_backtest(strategy, data)
            
            return {
                'sim_id': sim_id,
                'total_return': result.total_return,
                'sharpe_ratio': result.sharpe_ratio,
                'max_drawdown': result.max_drawdown,
                'volatility': result.volatility,
                'win_rate': result.win_rate
            }
        except Exception as e:
            logger.error(f"Error en simulación {sim_id}: {e}")
            return {
                'sim_id': sim_id,
                'total_return': 0,
                'sharpe_ratio': 0,
                'max_drawdown': -1,
                'volatility': 0,
                'win_rate': 0
            }

class GeneticOptimizer:
    """Optimizador genético para estrategias"""
    
    def __init__(self, strategy: BaseStrategy, data: Dict[str, pd.DataFrame]):
        self.strategy = strategy
        self.data = data
        self.engine = BacktestEngine()
        
        # Configurar DEAP
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)
        
        self.toolbox = base.Toolbox()
        
        logger.info("GeneticOptimizer inicializado")
    
    def optimize(self, param_ranges: Dict[str, Tuple[float, float]],
                population_size: int = 50,
                n_generations: int = 20,
                crossover_prob: float = 0.7,
                mutation_prob: float = 0.2) -> Dict[str, float]:
        """
        Optimiza parámetros usando algoritmo genético
        
        Args:
            param_ranges: Rangos de parámetros {nombre: (min, max)}
            population_size: Tamaño de población
            n_generations: Número de generaciones
            crossover_prob: Probabilidad de cruce
            mutation_prob: Probabilidad de mutación
        
        Returns:
            Mejores parámetros encontrados
        """
        param_names = list(param_ranges.keys())
        
        # Registrar funciones genéticas
        for i, (param_name, (min_val, max_val)) in enumerate(param_ranges.items()):
            self.toolbox.register(f"attr_{i}", np.random.uniform, min_val, max_val)
        
        # Crear individuo
        attr_list = [getattr(self.toolbox, f"attr_{i}") for i in range(len(param_names))]
        self.toolbox.register("individual", tools.initCycle, creator.Individual, attr_list, n=1)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        
        # Función de fitness
        def evaluate(individual):
            # Convertir individuo a diccionario de parámetros
            params = dict(zip(param_names, individual))
            
            # Actualizar estrategia con parámetros
            for param_name, value in params.items():
                if hasattr(self.strategy, param_name):
                    setattr(self.strategy, param_name, value)
            
            # Ejecutar backtest
            try:
                result = self.engine.run_backtest(self.strategy, self.data)
                # Usar Sharpe Ratio como fitness
                return (result.sharpe_ratio,)
            except:
                return (0,)
        
        self.toolbox.register("evaluate", evaluate)
        self.toolbox.register("mate", tools.cxBlend, alpha=0.5)
        self.toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.2, indpb=0.2)
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        
        # Ejecutar algoritmo genético
        population = self.toolbox.population(n=population_size)
        
        # Estadísticas
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("std", np.std)
        stats.register("min", np.min)
        stats.register("max", np.max)
        
        # Ejecutar evolución
        logger.info(f"Iniciando optimización genética con {population_size} individuos y {n_generations} generaciones")
        
        population, logbook = algorithms.eaSimple(
            population, self.toolbox,
            cxpb=crossover_prob,
            mutpb=mutation_prob,
            ngen=n_generations,
            stats=stats,
            verbose=True
        )
        
        # Obtener mejor individuo
        best_individual = tools.selBest(population, k=1)[0]
        best_params = dict(zip(param_names, best_individual))
        
        logger.info(f"Mejores parámetros encontrados: {best_params}")
        logger.info(f"Fitness (Sharpe Ratio): {best_individual.fitness.values[0]:.3f}")
        
        return best_params

class BacktestVisualizer:
    """Visualizador de resultados de backtesting"""
    
    @staticmethod
    def plot_results(results: BacktestResults, show_trades: bool = True) -> go.Figure:
        """Crea visualización completa de resultados"""
        fig = make_subplots(
            rows=4, cols=2,
            subplot_titles=(
                'Equity Curve', 'Returns Distribution',
                'Drawdown', 'Rolling Sharpe Ratio',
                'Monthly Returns Heatmap', 'Trade Analysis'
            ),
            specs=[
                [{"type": "scatter"}, {"type": "histogram"}],
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "scatter", "colspan": 2}, None],
                [{"type": "bar", "colspan": 2}, None]
            ],
            row_heights=[0.3, 0.3, 0.2, 0.2]
        )
        
        # 1. Equity Curve
        fig.add_trace(
            go.Scatter(
                x=results.equity_curve.index,
                y=results.equity_curve.values,
                mode='lines',
                name='Portfolio Value',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # Marcar trades si se solicita
        if show_trades and not results.trades.empty:
            buys = results.trades[results.trades['action'] == 'BUY']
            sells = results.trades[results.trades['action'] == 'SELL']
            
            if not buys.empty:
                fig.add_trace(
                    go.Scatter(
                        x=buys['date'],
                        y=[results.equity_curve.loc[d] for d in buys['date'] if d in results.equity_curve.index],
                        mode='markers',
                        name='Buy',
                        marker=dict(symbol='triangle-up', size=10, color='green')
                    ),
                    row=1, col=1
                )
            
            if not sells.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sells['date'],
                        y=[results.equity_curve.loc[d] for d in sells['date'] if d in results.equity_curve.index],
                        mode='markers',
                        name='Sell',
                        marker=dict(symbol='triangle-down', size=10, color='red')
                    ),
                    row=1, col=1
                )
        
        # 2. Returns Distribution
        fig.add_trace(
            go.Histogram(
                x=results.returns.values,
                nbinsx=50,
                name='Returns',
                marker_color='lightblue'
            ),
            row=1, col=2
        )
        
        # Añadir línea normal
        x_range = np.linspace(results.returns.min(), results.returns.max(), 100)
        normal_dist = stats.norm.pdf(x_range, results.returns.mean(), results.returns.std())
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=normal_dist * len(results.returns) * (results.returns.max() - results.returns.min()) / 50,
                mode='lines',
                name='Normal',
                line=dict(color='red', dash='dash')
            ),
            row=1, col=2
        )
        
        # 3. Drawdown
        cumulative = (1 + results.returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values * 100,
                mode='lines',
                name='Drawdown',
                fill='tozeroy',
                line=dict(color='red', width=1)
            ),
            row=2, col=1
        )
        
        # 4. Rolling Sharpe Ratio (252 días)
        rolling_sharpe = results.returns.rolling(252).apply(
            lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() != 0 else 0
        )
        
        fig.add_trace(
            go.Scatter(
                x=rolling_sharpe.index,
                y=rolling_sharpe.values,
                mode='lines',
                name='Rolling Sharpe',
                line=dict(color='purple', width=2)
            ),
            row=2, col=2
        )
        
        # 5. Monthly Returns Heatmap
        monthly_returns = results.returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        years = monthly_returns.index.year.unique()
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        heatmap_data = []
        for year in years:
            year_data = []
            for month in range(1, 13):
                try:
                    value = monthly_returns[(monthly_returns.index.year == year) & 
                                           (monthly_returns.index.month == month)].values[0]
                    year_data.append(value * 100)
                except:
                    year_data.append(0)
            heatmap_data.append(year_data)
        
        fig.add_trace(
            go.Heatmap(
                z=heatmap_data,
                x=months,
                y=years,
                colorscale='RdYlGn',
                zmid=0,
                text=[[f'{val:.1f}%' for val in row] for row in heatmap_data],
                texttemplate='%{text}',
                textfont={"size": 8}
            ),
            row=3, col=1
        )
        
        # 6. Trade Analysis
        if not results.trades.empty:
            trade_summary = pd.DataFrame({
                'Metric': ['Total Trades', 'Win Rate', 'Avg Win', 'Avg Loss', 'Profit Factor'],
                'Value': [
                    results.total_trades,
                    f'{results.win_rate:.1%}',
                    f'${results.avg_win:.2f}',
                    f'${results.avg_loss:.2f}',
                    f'{results.profit_factor:.2f}'
                ]
            })
            
            fig.add_trace(
                go.Bar(
                    x=trade_summary['Metric'],
                    y=[results.total_trades, results.win_rate * 100, 
                       results.avg_win, results.avg_loss, results.profit_factor],
                    text=trade_summary['Value'],
                    textposition='auto',
                    marker_color=['blue', 'green', 'lightgreen', 'lightcoral', 'orange']
                ),
                row=4, col=1
            )
        
        # Actualizar layout
        fig.update_layout(
            title=f"Backtest Results - Sharpe: {results.sharpe_ratio:.2f}, Total Return: {results.total_return:.1%}",
            showlegend=True,
            height=1200,
            template='plotly_white'
        )
        
        # Actualizar ejes
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_yaxes(title_text="Portfolio Value", row=1, col=1)
        fig.update_xaxes(title_text="Returns", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=1, col=2)
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=2)
        fig.update_yaxes(title_text="Sharpe Ratio", row=2, col=2)
        
        return fig
    
    @staticmethod
    def plot_optimization_results(optimization_results: List[Dict],
                                 param_name: str) -> go.Figure:
        """Visualiza resultados de optimización"""
        fig = go.Figure()
        
        param_values = [r['params'][param_name] for r in optimization_results]
        sharpe_values = [r['sharpe_ratio'] for r in optimization_results]
        
        fig.add_trace(go.Scatter(
            x=param_values,
            y=sharpe_values,
            mode='markers+lines',
            marker=dict(size=10, color=sharpe_values, colorscale='Viridis'),
            name='Sharpe Ratio'
        ))
        
        # Marcar el mejor
        best_idx = np.argmax(sharpe_values)
        fig.add_trace(go.Scatter(
            x=[param_values[best_idx]],
            y=[sharpe_values[best_idx]],
            mode='markers',
            marker=dict(size=15, color='red', symbol='star'),
            name='Best'
        ))
        
        fig.update_layout(
            title=f"Optimization Results: {param_name}",
            xaxis_title=param_name,
            yaxis_title="Sharpe Ratio",
            template='plotly_white'
        )
        
        return fig

# Instancia singleton global
backtest_engine = BacktestEngine()

if __name__ == "__main__":
    # Test del sistema
    logger.info("=== TEST DEL SISTEMA DE BACKTESTING ===")
    
    # Generar datos de prueba
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=1000, freq='D')
    
    test_data = {}
    for symbol in ['AAPL', 'MSFT', 'GOOGL']:
        prices = 100 * np.exp(np.cumsum(np.random.randn(1000) * 0.02))
        test_data[symbol] = pd.DataFrame({
            'open': prices * (1 + np.random.randn(1000) * 0.01),
            'high': prices * (1 + np.abs(np.random.randn(1000) * 0.02)),
            'low': prices * (1 - np.abs(np.random.randn(1000) * 0.02)),
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, 1000),
            'adjusted_close': prices,
            'log_returns': np.log(prices / np.roll(prices, 1))
        }, index=dates)
    
    print(f"\n📊 Datos de prueba: {len(test_data)} símbolos, {len(dates)} días")
    
    # Configuración de backtest
    config = BacktestConfig(
        initial_capital=100000,
        commission=0.001,
        slippage=0.0005,
        position_sizing_method='kelly'
    )
    
    print(f"\n⚙️ Configuración:")
    print(f"  Capital inicial: ${config.initial_capital:,.0f}")
    print(f"  Comisión: {config.commission:.2%}")
    print(f"  Slippage: {config.slippage:.2%}")
    print(f"  Método de sizing: {config.position_sizing_method}")
    
    # Crear estrategia simple de prueba
    from src.strategies.base import create_strategy
    strategy = create_strategy('ensemble', list(test_data.keys()))
    
    print(f"\n🎯 Estrategia: {strategy.name}")
    
    # Ejecutar backtest
    print("\n🚀 Ejecutando backtest...")
    results = backtest_engine.run_backtest(strategy, test_data, config)
    
    print(f"\n📈 Resultados:")
    print(f"  Retorno total: {results.total_return:.2%}")
    print(f"  Sharpe Ratio: {results.sharpe_ratio:.2f}")
    print(f"  Max Drawdown: {results.max_drawdown:.2%}")
    print(f"  Win Rate: {results.win_rate:.2%}")
    print(f"  Total trades: {results.total_trades}")
    
    print("\n✅ Test completado exitosamente")
# main.py
"""
Proyecto Quimera - Sistema de Trading Algorítmico con IA
Punto de entrada principal del sistema

Autor: Proyecto Quimera Team
Versión: 2.0.0
Fecha: 2024
"""
import requests
import sys
import os
from dotenv import load_dotenv
import argparse
import logging
from datetime import datetime, timedelta
import time
import signal
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
import warnings
import multiprocessing as mp

# Configuración de paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Importar módulos del sistema
from src.core.config_manager import config_manager, data_cache
from src.data.fetcher import data_fetcher
from src.data.processor import data_processor
from src.strategies.advanced_strategies import create_advanced_strategy, STRATEGY_REGISTRY
from src.risk.manager import risk_manager
from src.analysis.statistical import statistical_analysis
from src.analysis.network import network_analysis
from src.analysis.econophysics import econophysics_analysis
from src.backtesting.engine import BacktestEngine, BacktestConfig

# Suprimir warnings
warnings.filterwarnings('ignore')

# ASCII Art del proyecto
BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║      ██████╗ ██╗   ██╗██╗███╗   ███╗███████╗██████╗  █████╗      ║
║     ██╔═══██╗██║   ██║██║████╗ ████║██╔════╝██╔══██╗██╔══██╗     ║
║     ██║   ██║██║   ██║██║██╔████╔██║█████╗  ██████╔╝███████║     ║
║     ██║▄▄██║██║   ██║██║██║╚██╔╝██║██╔══╝  ██╔══██╗██╔══██║     ║
║     ╚██████╔╝╚██████╔╝██║██║ ╚═╝ ██║███████╗██║  ██║██║  ██║     ║
║     ╚══▀▀═╝  ╚═════╝ ╚═╝╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝     ║
║                                                                  ║
║            Sistema Avanzado de Trading Algorítmico v2.0          ║
║                    Powered by AI & Machine Learning              ║
╚══════════════════════════════════════════════════════════════════╝
"""
def run_connection_test():
        print("\n" + "="*50)
        print("🔬 EJECUTANDO TEST DE CONEXIÓN DIRECTA DESDE PYTHON 🔬")
        print("="*50)
        
        # Cargar la clave de API directamente desde .env
        load_dotenv()
        api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        
        if not api_key:
            print("❌ ERROR: No se encontró la API Key en el fichero .env")
            return

        print(f"🔑 Usando API Key que termina en: ...{api_key[-4:]}")
        
        url = "https://www.alphavantage.co/query"
        params = {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": "AAPL",
            "apikey": api_key,
            "entitlement": "delayed"
        }
        
        try:
            # Intentar la conexión con un timeout y verificación de SSL
            print("\n1. Intentando conectar a Alpha Vantage...")
            response = requests.get(url, params=params, timeout=20, verify=True)
            
            print(f"   - Código de Estado HTTP: {response.status_code}")
            
            # Levantar un error si la petición falló (ej. 4xx, 5xx)
            response.raise_for_status()
            
            print("✅ ¡Conexión exitosa!")
            
            # 2. Analizando la respuesta JSON
            print("\n2. Analizando la respuesta JSON...")
            data = response.json()
            
            if "Time Series (Daily)" in data:
                print("✅ ¡Datos de precios recibidos correctamente!")
                num_days = len(data["Time Series (Daily)"])
                print(f"   - Se recibieron datos para {num_days} días.")
            elif "Note" in data:
                print("⚠️ ADVERTENCIA: La API respondió con una nota. Esto usualmente indica un problema con el límite de llamadas.")
                print(f"   - Mensaje: {data['Note']}")
            elif "Error Message" in data:
                print("❌ ERROR: La API respondió con un mensaje de error.")
                print(f"   - Mensaje: {data['Error Message']}")
            else:
                print("❌ ERROR: La respuesta JSON no tiene el formato esperado.")
            
        except requests.exceptions.SSLError as e:
            print("\n❌ ERROR CRÍTICO DE SSL (CERTIFICADOS):")
            print("   - Python no puede verificar la conexión segura. Este es el problema más probable.")
            print("   - Solución: Puede que necesites actualizar los certificados de tu entorno Conda/Python.")
            print(f"   - Detalle del error: {e}")
        except requests.exceptions.RequestException as e:
            print(f"\n❌ ERROR CRÍTICO DE CONEXIÓN (REQUESTS):")
            print(f"   - No se pudo completar la petición de red desde Python.")
            print(f"   - Detalle del error: {e}")
        except Exception as e:
            print(f"\n❌ Ocurrió un error inesperado durante el test:")
            print(f"   - Detalle: {e}")
        
        print("="*50)
        print("🔬 FIN DEL TEST DE CONEXIÓN 🔬")
        print("="*50 + "\n")

run_connection_test()


class TradingSystem:
    """Sistema principal de trading"""
    
    def __init__(self, config_path: str = None):
        """
        Inicializa el sistema de trading
        
        Args:
            config_path: Ruta al archivo de configuración
        """
        self.logger = self._setup_logging()
        self.logger.info("=" * 70)
        self.logger.info("Iniciando Proyecto Quimera v2.0")
        self.logger.info("=" * 70)
        
        # Cargar configuración
        self.config = config_manager.config
        self.cache = data_cache
        
        # Estado del sistema
        self.running = False
        self.strategy = None
        self.last_update = datetime.now()
        self.performance_metrics = {}
        
        # Registrar manejadores de señales
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        # Información del sistema
        self.logger.info(f"Sistema inicializado con {mp.cpu_count()} cores de CPU")
        self.logger.info(f"Portfolio: {self.config.portfolio_tickers}")
        self.logger.info(f"Intervalo de actualización: {self.config.interval_minutes} minutos")
    
    def _setup_logging(self) -> logging.Logger:
        """Configura el sistema de logging"""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        # Crear logger
        logger = logging.getLogger("QuimeraSystem")
        logger.setLevel(logging.INFO)
        
        # Handler para archivo
        file_handler = logging.FileHandler(
            log_dir / f"quimera_{datetime.now():%Y%m%d_%H%M%S}.log"
        )
        file_handler.setLevel(logging.INFO)
        
        # Handler para consola
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formato
        formatter = logging.Formatter(
            '%(asctime)s | %(name)s | %(levelname)s | %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Agregar handlers
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def _signal_handler(self, signum, frame):
        """Maneja señales del sistema para shutdown graceful"""
        self.logger.info(f"Señal {signum} recibida. Deteniendo sistema...")
        self.stop()
        sys.exit(0)
    
    def initialize_strategy(self, strategy_type: str, symbols: List[str] = None):
        """
        Inicializa una estrategia de trading
        
        Args:
            strategy_type: Tipo de estrategia a usar
            symbols: Lista de símbolos a operar
        """
        if symbols is None:
            symbols = self.config.portfolio_tickers
        
        self.logger.info(f"Inicializando estrategia: {strategy_type}")
        
        try:
            # Crear estrategia
            self.strategy = create_advanced_strategy(
                strategy_type,
                symbols,
                lookback_period=252,
                confidence_threshold=0.6,
                max_position_size=self.config.max_position_exposure
            )
            
            # Entrenar modelos si es necesario
            self.logger.info("Entrenando modelos de ML...")
            training_data = self._load_training_data(symbols)
            
            if training_data:
                self.strategy.train_models(training_data)
                self.logger.info("✓ Modelos entrenados exitosamente")
            else:
                self.logger.warning("No hay suficientes datos para entrenar modelos")
            
            self.logger.info(f"✓ Estrategia {strategy_type} inicializada")
            
        except Exception as e:
            self.logger.error(f"Error inicializando estrategia: {e}")
            raise
    
    def _load_training_data(self, symbols: List[str]) -> Dict[str, Any]:
        """Carga datos históricos para entrenamiento"""
        training_data = {}
        
        self.logger.info(f"Cargando datos de entrenamiento para {len(symbols)} símbolos...")
        
        # Usar el fetcher para obtener datos
        batch_data = data_fetcher.get_batch_prices(symbols, use_cache=True)
        
        # Procesar datos
        for symbol, df in batch_data.items():
            if df is not None and not df.empty:
                # Procesar con indicadores técnicos
                processed_df = data_processor.process_price_data(df)
                training_data[symbol] = processed_df
                self.logger.debug(f"  {symbol}: {len(processed_df)} registros procesados")
        
        return training_data
    
    def run_live_trading(self):
        """Ejecuta el sistema de trading en modo live"""
        self.logger.info("Iniciando modo de trading en vivo")
        self.running = True
        
        if not self.strategy:
            self.logger.error("No hay estrategia inicializada")
            return
        
        iteration = 0
        while self.running:
            try:
                iteration += 1
                self.logger.info(f"\n{'='*60}")
                self.logger.info(f"Iteración #{iteration} - {datetime.now():%Y-%m-%d %H:%M:%S}")
                self.logger.info(f"{'='*60}")
                
                # 1. Actualizar datos de mercado
                self.logger.info("1. Actualizando datos de mercado...")
                market_data = self._update_market_data()
                
                # 2. Generar señales
                self.logger.info("2. Generando señales de trading...")
                signals = self.strategy.generate_signals(market_data)
                
                if signals:
                    self.logger.info(f"   → {len(signals)} señales generadas")
                    for signal in signals:
                        self.logger.info(f"     • {signal.symbol}: {signal.signal_type.name} "
                                       f"(confianza: {signal.confidence:.2%})")
                else:
                    self.logger.info("   → No hay nuevas señales")
                
                # 3. Validar con gestión de riesgo
                if signals:
                    self.logger.info("3. Validando señales con gestión de riesgo...")
                    validated_signals = self._validate_signals(signals, market_data)
                    self.logger.info(f"   → {len(validated_signals)} señales aprobadas")
                
                # 4. Ejecutar trades (simulado por ahora)
                if signals and validated_signals:
                    self.logger.info("4. Ejecutando trades...")
                    self._execute_trades(validated_signals, market_data)
                
                # 5. Actualizar métricas
                self.logger.info("5. Actualizando métricas de performance...")
                self._update_performance_metrics(market_data)
                
                # 6. Análisis de mercado periódico
                if iteration % 5 == 0:  # Cada 5 iteraciones
                    self.logger.info("6. Ejecutando análisis profundo de mercado...")
                    self._run_market_analysis(market_data)
                
                # 7. Generar alertas si es necesario
                self._check_alerts()
                
                # Esperar hasta la siguiente iteración
                wait_seconds = self.config.interval_minutes * 60
                self.logger.info(f"\n⏰ Esperando {self.config.interval_minutes} minutos hasta la próxima actualización...")
                
                # Actualizar cada minuto para permitir interrupciones
                for _ in range(wait_seconds // 60):
                    if not self.running:
                        break
                    time.sleep(60)
                    
            except KeyboardInterrupt:
                self.logger.info("Interrupción del usuario detectada")
                break
                
            except Exception as e:
                self.logger.error(f"Error en iteración {iteration}: {e}")
                self.logger.info("Continuando con la siguiente iteración...")
                time.sleep(60)  # Esperar 1 minuto antes de reintentar
        
        self.logger.info("Sistema de trading detenido")
    
    def _update_market_data(self) -> Dict[str, Any]:
        """Actualiza datos de mercado"""
        market_data = {}
        
        # Obtener snapshot del mercado
        snapshot = data_fetcher.get_market_snapshot()
        self.logger.info(f"   Estado del mercado: {snapshot['status']}")
        
        # Actualizar datos del portfolio
        portfolio_data = data_fetcher.update_portfolio_data(self.config.portfolio_tickers)
        
        for symbol, df in portfolio_data.items():
            if df is not None:
                # Procesar datos
                processed = data_processor.process_price_data(df)
                market_data[symbol] = processed
                
                # Log del último precio
                last_price = df['close'].iloc[-1] if 'close' in df.columns else 0
                self.logger.debug(f"   {symbol}: ${last_price:.2f}")
        
        self.last_update = datetime.now()
        return market_data
    
    def _validate_signals(self, signals, market_data):
        """Valida señales con el gestor de riesgo"""
        validated = []
        
        # Obtener posiciones actuales (simuladas por ahora)
        current_positions = []
        portfolio_value = 100000  # Valor simulado
        
        for signal in signals:
            approved, reason = risk_manager.validate_signal(
                signal,
                current_positions,
                market_data,
                portfolio_value
            )
            
            if approved:
                validated.append(signal)
                self.logger.info(f"   ✓ {signal.symbol}: Aprobada")
            else:
                self.logger.warning(f"   ✗ {signal.symbol}: Rechazada - {reason}")
        
        return validated
    
    def _execute_trades(self, signals, market_data):
        """Ejecuta trades (simulado)"""
        for signal in signals:
            self.logger.info(f"   → Ejecutando: {signal.symbol} {signal.signal_type.name} "
                           f"@ ${market_data[signal.symbol]['close'].iloc[-1]:.2f}")
            
            # Aquí se integraría con un broker real
            # Por ahora solo registramos la intención
    
    def _update_performance_metrics(self, market_data):
        """Actualiza métricas de performance"""
        # Calcular métricas básicas
        self.performance_metrics = {
            'last_update': datetime.now(),
            'portfolio_value': 100000,  # Simulado
            'daily_pnl': 0,
            'total_return': 0,
            'sharpe_ratio': 0
        }
        
        self.logger.info(f"   Portfolio: ${self.performance_metrics['portfolio_value']:,.2f}")
    
    def _run_market_analysis(self, market_data):
        """Ejecuta análisis profundo del mercado"""
        try:
            # Análisis estadístico
            self.logger.info("   • Ejecutando análisis estadístico...")
            stat_results = statistical_analysis.run_complete_analysis(market_data)
            
            # Detectar régimen de mercado
            regime = stat_results.get('regimes', {})
            if regime:
                self.logger.info(f"     Régimen detectado: {regime.get('current_regime', 'Unknown')}")
            
            # Análisis de riesgo sistémico (solo si hay suficientes símbolos)
            if len(market_data) >= 3:
                self.logger.info("   • Ejecutando análisis de red...")
                # Preparar datos de retornos
                returns_dict = {}
                for symbol, df in market_data.items():
                    if 'log_returns' in df.columns:
                        returns_dict[symbol] = df['log_returns']
                
                if returns_dict:
                    returns_df = pd.DataFrame(returns_dict).dropna()
                    network_results = network_analysis.analyze_portfolio_network(returns_df)
                    
                    systemic_risk = network_results.get('systemic_risk', {})
                    risk_score = systemic_risk.get('systemic_risk_score', 0)
                    self.logger.info(f"     Riesgo sistémico: {risk_score:.2f} ({systemic_risk.get('risk_level', 'MEDIUM')})")
            
        except Exception as e:
            self.logger.error(f"Error en análisis de mercado: {e}")
    
    def _check_alerts(self):
        """Verifica y genera alertas del sistema"""
        alerts = []
        
        # Verificar drawdown
        if self.performance_metrics.get('daily_pnl', 0) < -self.config.max_drawdown * 100000:
            alerts.append("⚠️ ALERTA: Límite de pérdida diaria alcanzado")
        
        # Verificar volatilidad del mercado
        # (implementación simplificada)
        
        for alert in alerts:
            self.logger.warning(alert)
    
    def run_backtest(self, strategy_type: str, start_date: str = None, end_date: str = None):
        """
        Ejecuta backtest de una estrategia
        
        Args:
            strategy_type: Tipo de estrategia
            start_date: Fecha de inicio (YYYY-MM-DD)
            end_date: Fecha de fin (YYYY-MM-DD)
        """
        self.logger.info(f"Ejecutando backtest de estrategia {strategy_type}")
        
        # Inicializar estrategia
        self.initialize_strategy(strategy_type)
        
        # Configuración de backtest
        config = BacktestConfig(
            initial_capital=100000,
            commission=0.001,
            slippage=0.0005,
            risk_free_rate=0.02,
            start_date=datetime.strptime(start_date, '%Y-%m-%d') if start_date else None,
            end_date=datetime.strptime(end_date, '%Y-%m-%d') if end_date else None
        )
        
        # Cargar datos históricos
        self.logger.info("Cargando datos históricos...")
        historical_data = self._load_training_data(self.config.portfolio_tickers)
        
        # Ejecutar backtest
        engine = BacktestEngine(config)
        results = engine.run_backtest(self.strategy, historical_data, config)
        
        # Mostrar resultados
        self.logger.info("\n" + "="*60)
        self.logger.info("RESULTADOS DEL BACKTEST")
        self.logger.info("="*60)
        self.logger.info(f"Retorno Total: {results.total_return:.2%}")
        self.logger.info(f"Retorno Anual: {results.annual_return:.2%}")
        self.logger.info(f"Sharpe Ratio: {results.sharpe_ratio:.2f}")
        self.logger.info(f"Max Drawdown: {results.max_drawdown:.2%}")
        self.logger.info(f"Win Rate: {results.win_rate:.2%}")
        self.logger.info(f"Total Trades: {results.total_trades}")
        self.logger.info(f"Profit Factor: {results.profit_factor:.2f}")
        self.logger.info("="*60)
        
        return results
    
    def run_analysis(self):
        """Ejecuta análisis completo del mercado"""
        self.logger.info("Ejecutando análisis completo del mercado")
        
        # Cargar datos
        market_data = self._update_market_data()
        
        # 1. Análisis Estadístico
        self.logger.info("\n1. ANÁLISIS ESTADÍSTICO")
        self.logger.info("-" * 40)
        stat_results = statistical_analysis.run_complete_analysis(market_data)
        
        # Mostrar resultados clave
        for symbol in list(market_data.keys())[:3]:  # Primeros 3 símbolos
            if symbol in stat_results.get('volatility', {}):
                vol_data = stat_results['volatility'][symbol]
                if isinstance(vol_data, dict) and 'best_model' in vol_data:
                    self.logger.info(f"{symbol}:")
                    self.logger.info(f"  Mejor modelo GARCH: {vol_data['best_model']}")
                    if 'best_params' in vol_data:
                        self.logger.info(f"  Volatilidad actual: {vol_data['best_params'].get('current_volatility', 0):.2%}")
        
        # 2. Análisis de Red
        if len(market_data) >= 3:
            self.logger.info("\n2. ANÁLISIS DE RED")
            self.logger.info("-" * 40)
            
            # Preparar datos
            returns_dict = {}
            for symbol, df in market_data.items():
                if 'log_returns' in df.columns:
                    returns_dict[symbol] = df['log_returns']
            
            if returns_dict:
                import pandas as pd
                returns_df = pd.DataFrame(returns_dict).dropna()
                network_results = network_analysis.analyze_portfolio_network(returns_df)
                
                # Mostrar métricas de red
                stats = network_results.get('network_stats', {})
                self.logger.info(f"Nodos: {stats.get('n_nodes', 0)}")
                self.logger.info(f"Densidad: {stats.get('density', 0):.3f}")
                self.logger.info(f"Clustering promedio: {stats.get('avg_clustering', 0):.3f}")
                
                # Activos influyentes
                influential = network_results.get('influential_assets', {}).get('composite', [])
                if influential:
                    self.logger.info(f"Activos más influyentes: {', '.join(influential[:3])}")
        
        # 3. Análisis de Econofísica
        self.logger.info("\n3. ANÁLISIS DE ECONOFÍSICA")
        self.logger.info("-" * 40)
        
        # Tomar el primer símbolo para análisis
        first_symbol = list(market_data.keys())[0]
        eco_results = econophysics_analysis.run_complete_analysis(market_data[first_symbol])
        
        # Mostrar resultados
        chaos = eco_results.get('chaos', {}).get('lyapunov', {})
        self.logger.info(f"Sistema caótico: {chaos.get('is_chaotic', False)}")
        if chaos.get('is_chaotic'):
            self.logger.info(f"Horizonte de predictibilidad: {chaos.get('predictability_horizon', 0):.1f} períodos")
        
        complexity = eco_results.get('complexity_metrics', {})
        self.logger.info(f"Score de complejidad: {complexity.get('total_complexity_score', 0):.2f}")
        self.logger.info(f"Interpretación: {complexity.get('interpretation', 'N/A')}")
    
    def stop(self):
        """Detiene el sistema de trading"""
        self.logger.info("Deteniendo sistema de trading...")
        self.running = False
        
        # Limpiar recursos
        if hasattr(data_fetcher, 'executor'):
            data_fetcher.executor.shutdown(wait=False)
        if hasattr(data_processor, 'executor'):
            data_processor.process_pool.shutdown(wait=False)
            data_processor.thread_pool.shutdown(wait=False)
        
        # Limpiar caché antiguo
        self.cache.cleanup_old_data(days_to_keep=30)
        
        self.logger.info("Sistema detenido correctamente")

    


def main():
    """Función principal del programa"""
    print(BANNER)
    
    # Parser de argumentos
    parser = argparse.ArgumentParser(
        description='Proyecto Quimera - Sistema de Trading Algorítmico',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        'mode',
        choices=['live', 'backtest', 'analysis', 'gui'],
        help='Modo de ejecución del sistema'
    )
    
    parser.add_argument(
        '--strategy',
        choices=list(STRATEGY_REGISTRY.keys()),
        default='hybrid_adaptive',
        help='Estrategia de trading a utilizar'
    )
    
    parser.add_argument(
        '--symbols',
        nargs='+',
        help='Símbolos a operar (ej: AAPL MSFT GOOGL)'
    )
    
    parser.add_argument(
        '--start-date',
        type=str,
        help='Fecha de inicio para backtest (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--end-date',
        type=str,
        help='Fecha de fin para backtest (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        help='Ruta al archivo de configuración'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Mostrar logs detallados'
    )
    
    args = parser.parse_args()
    
    # Configurar logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Inicializar sistema
        system = TradingSystem(args.config)
        
        # Ejecutar según el modo seleccionado
        if args.mode == 'live':
            print("\n🚀 Iniciando Trading en Vivo")
            print("="*60)
            
            # Inicializar estrategia
            symbols = args.symbols or system.config.portfolio_tickers
            system.initialize_strategy(args.strategy, symbols)
            
            # Ejecutar trading
            system.run_live_trading()
            
        elif args.mode == 'backtest':
            print("\n📈 Ejecutando Backtest")
            print("="*60)
            
            # Ejecutar backtest
            results = system.run_backtest(
                args.strategy,
                args.start_date,
                args.end_date
            )
            
            # Guardar resultados
            results_file = f"backtest_results_{datetime.now():%Y%m%d_%H%M%S}.json"
            with open(results_file, 'w') as f:
                json.dump({
                    'strategy': args.strategy,
                    'total_return': results.total_return,
                    'sharpe_ratio': results.sharpe_ratio,
                    'max_drawdown': results.max_drawdown,
                    'win_rate': results.win_rate,
                    'total_trades': results.total_trades
                }, f, indent=2)
            
            print(f"\n✅ Resultados guardados en: {results_file}")
            
        elif args.mode == 'analysis':
            print("\n🔬 Ejecutando Análisis de Mercado")
            print("="*60)
            
            # Ejecutar análisis
            system.run_analysis()
            
        elif args.mode == 'gui':
            print("\n🖥️ Iniciando Dashboard Web")
            print("="*60)
            print("Abriendo en el navegador...")
            
            # Importar y ejecutar dashboard
            import streamlit.web.cli as stcli
            gui_path = Path(__file__).parent / "src" / "gui" / "dashboard.py"
            
            sys.argv = ["streamlit", "run", str(gui_path)]
            sys.exit(stcli.main())
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupción del usuario")
        system.stop()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        logging.error(f"Error fatal: {e}", exc_info=True)
        sys.exit(1)
    
    finally:
        print("\n👋 Proyecto Quimera finalizado")

if __name__ == "__main__":
    main()
# Fichero: main.py (Versión final, funcional y robusta)
"""
Proyecto Quimera - Sistema de Trading Algorítmico con IA
Punto de entrada principal del sistema. Soporta múltiples modos de ejecución:
- gui: Lanza el dashboard web interactivo.
- live: Inicia el bot de trading en tiempo real (simulado).
- backtest: Ejecuta una simulación histórica de una estrategia.
- analysis: Realiza un análisis profundo del mercado y lo muestra en consola.
"""

import sys
import os
import argparse
import logging
from datetime import datetime
import time
from pathlib import Path
import warnings
import json
#Cargamos el .env en memoria
from dotenv import load_dotenv
load_dotenv() 


def setup_main_logging() -> logging.Logger:
    """Configura un logger básico para la consola para el main.py."""
    logger = logging.getLogger("QuimeraCLI")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s | %(name)s | %(levelname)s | %(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    return logger


def run_connection_test():
    """Ejecuta un test de conexión directo a la API para depurar problemas de SSL/red."""
    print("\n" + "="*50)
    print("🔬 EJECUTANDO TEST DE CONEXIÓN DIRECTA DESDE PYTHON 🔬")
    print("="*50)

    # Cargar la clave de API directamente desde .env
    from dotenv import load_dotenv
    import os
    import requests
    load_dotenv()
    api_key = os.getenv('ALPHA_VANTAGE_API_KEY')

    if not api_key:
        print("❌ ERROR: No se encontró la API Key en el fichero .env")
        return

    print(f"🔑 Usando API Key que termina en: ...{api_key[-4:]}")

    url = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": "AAPL",
        "apikey": api_key,
        "entitlement": "delayed"
    }

    try:
        print("\n1. Intentando conectar a Alpha Vantage...")
        # Usamos verify=True para forzar la verificación de SSL, que es donde suele fallar.
        response = requests.get(url, params=params, timeout=20, verify=True)

        print(f"   - Código de Estado HTTP: {response.status_code}")
        response.raise_for_status() # Lanza un error si la petición falló

        print("✅ ¡Conexión exitosa!")

        print("\n2. Analizando la respuesta JSON...")
        data = response.json()

        if "Time Series (Daily)" in data:
            print("✅ ¡Datos de precios recibidos correctamente!")
        elif "Note" in data:
            print(f"⚠️ ADVERTENCIA (Límite de API): {data['Note']}")
        elif "Error Message" in data:
            print(f"❌ ERROR (API): {data['Error Message']}")
        else:
            print("❌ ERROR: La respuesta JSON no tiene el formato esperado.")

    except requests.exceptions.SSLError as e:
        print("\n❌ ERROR CRÍTICO DE SSL (CERTIFICADOS):")
        print("   - Este es el problema más probable. Tu entorno Python/Conda no puede verificar la conexión segura.")
        print(f"   - Detalle del error: {e}")
    except requests.exceptions.RequestException as e:
        print(f"\n❌ ERROR CRÍTICO DE CONEXIÓN (REQUESTS):")
        print(f"   - No se pudo completar la petición de red.")
        print(f"   - Detalle del error: {e}")
    except Exception as e:
        print(f"\n❌ Ocurrió un error inesperado:")
        print(f"   - Detalle: {e}")

    print("="*50)
    print("🔬 FIN DEL TEST DE CONEXIÓN 🔬")
    print("="*50 + "\n")

# Llama a la función justo al inicio
run_connection_test()


# --- Punto de Entrada del Programa ---
def main():
    """
    Función principal que parsea argumentos y lanza el modo de ejecución correcto
    utilizando importaciones dinámicas para evitar conflictos.
    """
    logger = setup_main_logging()
    
    # ... (Banner ASCII Art) ...
    
    parser = argparse.ArgumentParser(
        description='Proyecto Quimera - Sistema de Trading Algorítmico',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('mode', choices=['live', 'backtest', 'analysis', 'gui'], help='Modo de ejecución del sistema')
    parser.add_argument('--strategy', default='hybrid_adaptive', help='Estrategia a utilizar en modo live o backtest')
    parser.add_argument('--start-date', type=str, help='Fecha de inicio para backtest (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, help='Fecha de fin para backtest (YYYY-MM-DD)')
    
    args = parser.parse_args()
    warnings.filterwarnings('ignore')

    try:
        if args.mode == 'gui':
            logger.info("Iniciando Dashboard Web...")
            
            # Importar streamlit solo cuando es estrictamente necesario
            import streamlit.web.cli as stcli
            gui_path = Path(__file__).parent / "src" / "gui" / "dashboard.py"
            
            # Lanzar el proceso de Streamlit
            sys.argv = ["streamlit", "run", str(gui_path), "--server.port=8501"]
            sys.exit(stcli.main())
            
        else:
            # Para los otros modos, ahora es seguro importar los módulos del sistema
            from src.core.config_manager import config_manager
            from src.backtesting.engine import BacktestConfig
            
            # La clase TradingSystem ahora reside aquí para manejar los modos de consola
            class TradingSystem:
                def __init__(self):
                    self.logger = logger
                    self.config = config_manager.config
                    self.strategy = None

                def initialize_strategy(self, strategy_type: str, symbols: list = None):
                    from src.strategies.advanced_strategies import create_advanced_strategy
                    from src.data.fetcher import data_fetcher
                    from src.data.processor import data_processor
                    
                    symbols = symbols or self.config.portfolio_tickers
                    self.logger.info(f"Inicializando estrategia: {strategy_type} para {symbols}")
                    self.strategy = create_advanced_strategy(strategy_type, symbols)
                    
                    self.logger.info("Entrenando modelos de la estrategia...")
                    raw_data = data_fetcher.get_batch_prices(symbols)
                    training_data = data_processor.process_portfolio_batch(raw_data)
                    self.strategy.train_models(training_data)
                    self.logger.info("✓ Modelos entrenados.")

                def run_backtest(self, strategy_type: str, start_date: str, end_date: str):
                    from src.backtesting.engine import BacktestEngine
                    from src.data.fetcher import data_fetcher
                    from src.data.processor import data_processor

                    self.logger.info(f"Ejecutando backtest de {strategy_type} de {start_date} a {end_date}")
                    self.initialize_strategy(strategy_type)
                    
                    config = BacktestConfig(
                        start_date=datetime.strptime(start_date, '%Y-%m-%d') if start_date else None,
                        end_date=datetime.strptime(end_date, '%Y-%m-%d') if end_date else None
                    )
                    
                    raw_data = data_fetcher.get_batch_prices(self.strategy.symbols)
                    processed_data = data_processor.process_portfolio_batch(raw_data)

                    engine = BacktestEngine(config)
                    results = engine.run_backtest(self.strategy, processed_data)
                    
                    self.logger.info("\n" + "="*60 + "\nRESULTADOS DEL BACKTEST\n" + "="*60)
                    self.logger.info(f"Retorno Total: {results.total_return:.2%}")
                    self.logger.info(f"Sharpe Ratio: {results.sharpe_ratio:.2f}")
                    self.logger.info(f"Max Drawdown: {results.max_drawdown:.2%}")
                    self.logger.info(f"Win Rate: {results.win_rate:.2%}")
                    self.logger.info("="*60)

                # Las funciones para 'live' y 'analysis' seguirían un patrón similar
                def run_live_trading(self, strategy_type: str):
                    self.logger.info(f"Iniciando trading en vivo con la estrategia {strategy_type}...")
                    # Aquí iría el bucle de trading en vivo
                    self.logger.warning("El modo de trading en vivo es una simulación y no está conectado a un broker.")
                    self.initialize_strategy(strategy_type)
                    # ...bucle...
                
                def run_analysis(self):
                    self.logger.info("Ejecutando análisis completo del mercado...")
                    # Aquí iría la lógica para el análisis completo en consola
            
            # Crear instancia y ejecutar el modo de consola seleccionado
            system = TradingSystem()
            if args.mode == 'live':
                system.run_live_trading(args.strategy)
            elif args.mode == 'backtest':
                if not args.start_date or not args.end_date:
                    logger.error("Para el modo backtest, se requieren --start-date y --end-date.")
                    sys.exit(1)
                system.run_backtest(args.strategy, args.start_date, args.end_date)
            elif args.mode == 'analysis':
                system.run_analysis()

    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupción del usuario detectada. Saliendo.")
    except Exception as e:
        logger.critical(f"Error fatal en main.py: {e}", exc_info=True)
        sys.exit(1)
    finally:
        print("\n👋 Proyecto Quimera finalizado.")

if __name__ == "__main__":
    # Asegurar que la ruta del proyecto esté disponible
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    main()
