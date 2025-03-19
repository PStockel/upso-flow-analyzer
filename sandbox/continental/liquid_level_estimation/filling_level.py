
from collections import deque
import numpy as np
# import matplotlib.pyplot as plt

# function to normalize data between minimum and maximum value
def normalize(x,maxx,minx):
    y= (x-minx)/(maxx-minx)
    y[y>1]=1
    y[y<0]=0
    return y

# function calculating a moving average for a data batch
def movmean_batch(x,k):

    k2 = int(np.ceil((k-1)/2))
    x1=x
    x1 = np.insert(x1,0,np.ones(k2)*np.mean(x[:k2+1]))
    k2 = int(np.floor((k-1)/2))
    x1 = np.insert(x1,len(x1),np.ones(k2)*np.mean(x[-(k2+1):]))

    return  np.convolve(x1, np.ones(k)/k, mode='valid')



class fillingLevel: 
    """
    fillingLevel is used to estimate the liquid level in a pipe. 
    It was designed based on the data from gas-lift wells in North Dakota (Continental)
    It assumes annular or stratified wavy flow conditions

    init (method): inits class using paramteres of measurement configuration 
    estimate (method): estimates liquid level based on continous stream of single bscans
    estimate_batch (method): estimates lqiuid level for batch of data

    movmean_buffer (method): moving average based on buffered values and timestamps
    set_minmax(method): calculates minimum and maximum levels for normalization

    """

    def __init__(self,fs_ascan,fs_bscan,n_ascans):

        self.fs_ascan = fs_ascan
        self.fs_bscan = fs_bscan
        self.n_ascans = n_ascans

        self.direct_minimum_min2max  = 300
        self.direct_minlevel = None
        self.direct_maxlevel = None
        self.direct_meanlevel = None
        self.direct_max2min =None
        self.direct_std = None
        self.direct_signal_idx =None

        self.transm_minimum_min2max  = 300
        self.transm_minlevel = None
        self.transm_maxlevel = None
        self.transm_meanlevel = None
        self.transm_max2min =None
        self.transm_signal_idx =None

        # duration used for confident estimation of maximum and minimum level
        self.T_conf = 60*30
        self.buffer_len =int(self.T_conf*self.fs_bscan)

        # circular buffers for storing the values used for calculating the min and max level
        self.direct_mean_buffer = deque([], maxlen=self.buffer_len )
        self.transm_mean_buffer = deque([], maxlen=self.buffer_len )
        self.direct_timestamp_buffer = deque([], maxlen=self.buffer_len )
        self.transm_timestamp_buffer = deque([], maxlen=self.buffer_len )

        filling_angles = np.array([30, 60, 90, 135,180])*np.pi/180
        self.filling_percent = (1/(2*np.pi)*(2*filling_angles-np.sin(2*filling_angles))).reshape((-1,1))

        self.ema_timestamp =None
        self.ema_lam =0.01
        self.filling_level_ema =None

        self.flow_condition = None
        self.highest_evaluable_sensor = None



    # method for 
    def estimate(self,direct:np.ndarray,transm:np.ndarray,timestamp)->np.ndarray:
        """
        Estimating the filling level using a continpous stream of bscans as input

        direct (np.ndarray): input bscans with direct signal measurements (full bscans or direct signal magnitues)
        transm (np.ndarray): input bscans with trasnmission signal measurements (full bscans or direct signal magnitues)
        timestamp (float): timestamp of bscan

        return: 
        filling level (np.ndarray)
        filling level_mm (np.ndarray): filling level smoothed with exponential moving average
        """

# --- Process direct signals ------------------------#
        if isinstance(direct,np.ndarray):
            # input as full bscans
            if direct.ndim==3:
                if self.direct_signal_idx == None:
                    self.direct_signal_idx = np.argmax(np.mean(abs(direct),axis=1),axis=1)
                direct_mag = np.array([direct[i,:,self.direct_signal_idx[i]] for i in range(5)])      
            # input as direct signal magnitude
            else:
                direct_mag = abs(direct)

            mean_val_direct = np.mean(direct_mag,axis=1)

            cur_direct_std = np.mean(np.std(direct_mag,axis=1),axis=0)
            if self.direct_std==None: 
                self.direct_std = cur_direct_std 
            else:
                # update exponential moving average depending on how long no data was received
                oneminlam = (1-self.ema_lam)**(timestamp-self.ema_timestamp)*self.fs_bscan
                self.direct_std = self.direct_std*oneminlam  +cur_direct_std*(1-oneminlam) 


            # buffer mean_val
            self.direct_mean_buffer.append((mean_val_direct))
            self.direct_timestamp_buffer.append((timestamp))

            # get moving mean for timestamp
            mm_direct = self.movmean_buffer(timestamp,self.direct_timestamp_buffer,self.direct_mean_buffer)

            direct_mag_0mm = direct_mag-mm_direct.reshape((5,-1))

            self.direct_minimum_min2max = np.maximum(self.direct_std*2,150)


            self.direct_minlevel,self.direct_maxlevel = self.set_minmax(direct_mag_0mm,self.direct_minlevel,self.direct_maxlevel,self.direct_minimum_min2max)
            

            if (self.direct_maxlevel[4]-self.direct_minlevel[4])>self.direct_minimum_min2max:
                self.flow_condition="annular"
                self.highest_evaluable_sensor = 2 # think of more sophisticated method for chosing highest sesnor
            else:
                self.flow_condition="stratified_wavy"
                self.highest_evaluable_sensor=5
            

            direct_normalized = normalize(-direct_mag_0mm[:self.highest_evaluable_sensor],-self.direct_minlevel[:self.highest_evaluable_sensor],-self.direct_maxlevel[:self.highest_evaluable_sensor])
            filling_level_activation =direct_normalized>0.5


            filling_level_direct = np.max(filling_level_activation*self.filling_percent[:self.highest_evaluable_sensor],axis=0)
        else:
            filling_level_direct=None

# --- Process transmission signals ------------------------#
        if isinstance(transm,np.ndarray):


            # input as full bscans
            if transm.ndim==3:
                if self.transm_signal_idx == None:
                    self.transm_signal_idx = np.argmax(np.mean(abs(transm),axis=1),axis=1)
                transm_mag = np.array([transm[i,:,self.direct_signal_idx[i]] for i in range(3)])      
            # input as direct signal magnitude
            else:
                transm_mag = abs(transm)

            mean_val_transm = np.mean(transm_mag,axis=1)

            self.transm_timestamp_buffer.append((timestamp))
            self.transm_mean_buffer.append((mean_val_transm))
            
            # get moving mean for timestamp
            mm_transm = self.movmean_buffer(timestamp,self.transm_timestamp_buffer,self.transm_mean_buffer)

            transm_mag_0mm = transm_mag-mm_transm.reshape((3,-1))

            if isinstance(direct,np.ndarray):
                self.transm_minimum_min2max = self.direct_minimum_min2max/np.std(direct_mag[0,:])*np.std(transm_mag[0,:])
            else:
                self.transm_minimum_min2max =300

            self.transm_minlevel,self.transm_maxlevel = self.set_minmax(transm_mag_0mm,self.transm_minlevel,self.transm_maxlevel,self.transm_minimum_min2max)
            
            transm_normalized = normalize(-transm_mag_0mm,-self.transm_minlevel,-self.transm_maxlevel)

            max_level= self.filling_percent[1]
            min_level= 0

            filling_level_transm = transm_normalized[0,:] *(max_level-min_level)+min_level
        else:
            filling_level_transm=None

# --------------- set filling level ----------------------#
        if not isinstance(direct,np.ndarray):
            filling_level=filling_level_transm
        elif not isinstance(transm,np.ndarray):
            filling_level=filling_level_direct
        else:
            filling_level = (filling_level_direct+filling_level_transm)/2


        filling_level_ema_bscan =filling_level.copy()
        if self.filling_level_ema==None:
            self.filling_level_ema = filling_level[0]
        else:
            # update exponential moving average depending on how long no data was received
            oneminlam = (1-self.ema_lam)**(timestamp-self.ema_timestamp)*self.fs_bscan
            self.filling_level_ema= self.filling_level_ema*oneminlam  +filling_level[0]*(1-oneminlam) 
            filling_level_ema_bscan[0] = self.filling_level_ema
        for i in range(1,len(filling_level)):
            self.filling_level_ema = self.filling_level_ema*(1-self.ema_lam )+filling_level[i]*self.ema_lam 
            filling_level_ema_bscan[i]=self.filling_level_ema
        self.ema_timestamp=timestamp

        return filling_level,filling_level_ema_bscan


    def estimate_batch(self,direct:np.ndarray,transm:np.ndarray,timestamps):
        """
        Estimating the filling level using a batch of bscans as input

        direct (np.ndarray): input bscans with direct signal measurements (full bscans or direct signal magnitues)
        transm (np.ndarray): input bscans with trasnmission signal measurements (full bscans or direct signal magnitues)
        timestamp (float): timestamp of bscan

        return: 
        filling level (np.ndarray)
        filling level_mm (np.ndarray): filling level smoothed with exponential moving average
        """

        # --- Process direct signals ------------------------#
        if isinstance(direct,np.ndarray):        
            # input as full bscans
            if direct.ndim==4:
                if self.direct_signal_idx == None:
                    mean_val=np.mean(np.mean(abs(direct),axis=2),axis=0)
                    self.direct_signal_idx = np.argmax(mean_val,axis=1)
                direct_mag = np.array([direct[:,i,:,self.direct_signal_idx[i]] for i in range(5)])
            
            # input as direct signal magnitude
            else:
                direct_mag = abs(direct)
            direct_mag_mean = np.mean(abs(direct_mag),axis=2,keepdims=True)


            if direct_mag.shape[1]>=self.buffer_len:

                direct_mag_mm = np.array([ movmean_batch(direct_mag_mean[i,:,0],20) for i in range(5)]).reshape((5,direct_mag_mean.shape[1],1))
                mm_direct = np.tile(direct_mag_mm,(1,1,self.n_ascans))

                # buffer mean_val
                for i in range(len(timestamps)):
                    self.direct_mean_buffer.append(direct_mag_mean[:,i-self.buffer_len,0])
                    self.direct_timestamp_buffer.append(timestamps[i-self.buffer_len])
            else:
                # buffer mean_val
                for i in range(self.buffer_len):
                    self.direct_mean_buffer.append(direct_mag_mean[:,i-self.buffer_len,0])
                    self.direct_timestamp_buffer.append(timestamps[i])
                mm_direct= np.zeros(direct_mag.shape)    
                # get moving mean for timestamp
                for i in range(len(timestamps)):
                    mm_direct[:,i,0] = self.movmean_buffer(timestamps[i],self.direct_timestamp_buffer,self.direct_mean_buffer)


            cur_direct_std = np.mean(np.mean(np.std(direct_mag,axis=2),axis=1))
            if self.direct_std==None: 
                self.direct_std = cur_direct_std 
            else:
                # update exponential moving average depending on how long no data was received
                oneminlam = (1-self.ema_lam)**(timestamps[int(len(timestamps)/2)]-self.ema_timestamp)*self.fs_bscan
                self.direct_std = self.direct_std*oneminlam  +cur_direct_std*(1-oneminlam) 


            direct_mag_0mm = (direct_mag-mm_direct).reshape((5,-1))

            
            self.direct_minimum_min2max = np.maximum(self.direct_std*3,150)

            self.direct_minlevel,self.direct_maxlevel = self.set_minmax(direct_mag_0mm,self.direct_minlevel,self.direct_maxlevel,self.direct_minimum_min2max)

            if (self.direct_maxlevel[4]-self.direct_minlevel[4])>self.direct_minimum_min2max:
                self.flow_condition="annular"
                self.highest_evaluable_sensor =2
            else:
                self.flow_condition="stratified_wavy"
                self.highest_evaluable_sensor =5

            print(self.flow_condition)
            
            direct_normalized = normalize(-direct_mag_0mm[:self.highest_evaluable_sensor,:],-self.direct_minlevel[:self.highest_evaluable_sensor],-self.direct_maxlevel[:self.highest_evaluable_sensor])

            # plt.plot((direct_normalized+np.arange(self.highest_evaluable_sensor).reshape((self.highest_evaluable_sensor,1))).transpose())

            filling_level_activation =direct_normalized>0.5

            filling_level_direct = np.max(filling_level_activation*self.filling_percent[:self.highest_evaluable_sensor],axis=0)
        else:
            filling_level_direct=None

        # --- Process transmission signals ------------------------#
        if isinstance(transm,np.ndarray):
            # input as full bscans
            if transm.ndim==4:
                if self.transm_signal_idx == None:
                    mean_val=np.mean(np.mean(abs(transm),axis=2),axis=0)
                    self.transm_signal_idx = np.argmax(mean_val,axis=1)
                transm_mag = np.array([transm[:,i,:,self.transm_signal_idx[i]] for i in range(3)])
            
            # input as transmission signal magnitude
            else:
                transm_mag = abs(transm)
            transm_mag_mean = np.mean(abs(transm_mag),axis=2,keepdims=True)

            # remove moving average from transmission signals
            if transm_mag.shape[1]>=self.buffer_len:
                transm_mag_mm = np.array([ movmean_batch(transm_mag_mean[i,:,0],20) for i in range(3)]).reshape((3,transm_mag_mean.shape[1],1))
                mm_transm = np.tile(transm_mag_mm,(1,1,self.n_ascans))

                # buffer mean_val
                for i in range(len(timestamps)):
                    self.transm_mean_buffer.append(transm_mag_mean[:,i-self.buffer_len,0])
                    self.transm_timestamp_buffer.append(timestamps[i-self.buffer_len])
            else:
                # buffer mean_val
                for i in range(self.buffer_len):
                    self.transm_mean_buffer.append(transm_mag_mean[:,i,0])
                    self.trasnm_timestamp_buffer.append(timestamps[i])
                mm_transm= np.zeros(transm_mag.shape)    
                # get moving mean for timestamp
                for i in range(len(timestamps)):
                    mm_transm[:,i,0]  = self.movmean_buffer(timestamps[i],self.transm_timestamp_buffer,self.transm_mean_buffer)

            transm_mag_0mm = (transm_mag-mm_transm).reshape((3,-1))

            if isinstance(direct,np.ndarray):
                self.transm_minimum_min2max = self.direct_minimum_min2max/np.std(direct_mag[0,:])*np.std(transm_mag[0,:])
            else:
                self.transm_minimum_min2max =300

            self.transm_minlevel,self.transm_maxlevel = self.set_minmax(transm_mag_0mm,self.transm_minlevel,self.transm_maxlevel,self.transm_minimum_min2max)
            
            transm_normalized = normalize(-transm_mag_0mm,-self.transm_minlevel,-self.transm_maxlevel)
            
            idx = np.argmax(transm_normalized[0,:])
            max_level= filling_level_direct[idx]
            idx = np.argmin(transm_normalized[0,:])
            min_level= filling_level_direct[idx]

            filling_level_transm = transm_normalized[0,:] *(max_level-min_level)+min_level
        else:
            filling_level_transm=None

# --------------- set filling level ----------------------#
        if not isinstance(direct,np.ndarray):
            filling_level=filling_level_transm
        elif not isinstance(transm,np.ndarray):
            filling_level=filling_level_direct
        else:
            filling_level = (filling_level_direct+filling_level_transm)/2

        filling_level_ema_batch = filling_level.copy()
        if self.filling_level_ema==None:
            self.filling_level_ema = filling_level[i]
        else:
            # update exponential moving average depending on how long no data was received
            oneminlam = (1-self.ema_lam)**(timestamps[0]-self.ema_timestamp)*self.fs_bscan
            self.filling_level_ema= self.filling_level_ema*oneminlam  +filling_level[0]*(1-oneminlam) 
            filling_level_ema_batch[0] =self.filling_level_ema
        for i in range(1,len(filling_level)):
            self.filling_level_ema = self.filling_level_ema*(1-self.ema_lam) +filling_level[i]*self.ema_lam 
            filling_level_ema_batch[i] = self.filling_level_ema
        self.ema_timestamp =timestamps[-1]

        return filling_level,filling_level_ema_batch

    def set_minmax(self,mag:np.ndarray,minlevel,maxlevel, minimum_min2max ):
        """
        Calculates the minimum and maximum level based on input magnitudes and old values

        mag (np.ndarray): input magnitudes
        minlevel (float): current minimum level
        minlevel (float): current maximum level
        minimum_min2max (float): minimum distance between minimum and maximum

        return: 
        minlevel (float): updated minimum level
        minlevel (float): updated maximum level
        """

        # extract minumum and maximum from ordered statistic (to ignore outliers)
        sorted = np.sort(mag,axis=1)
        min_vals = sorted[:,int(0.05*mag.shape[1])].reshape((mag.shape[0],-1))
        max_vals = sorted[:,int((1-0.05)*mag.shape[1])].reshape((mag.shape[0],-1))
        min2max = max_vals-min_vals


        if np.any(minlevel) == None:
            minlevel =min_vals
            maxlevel=  minlevel+minimum_min2max 
            for i in range(len(min_vals)):
                if i <2:
                    if min2max[i]>minimum_min2max:
                        maxlevel[i] = max_vals[i] 
                else:
                    if min2max[i]>minimum_min2max:
                        maxlevel[i] = max_vals[i] 
                        minlevel[i] = min_vals[i]
                    else:
                        maxlevel[i] = max_vals[i] 
                        minlevel[i] = max_vals[i] - minimum_min2max 
            
        else:

            update_idx = max_vals>maxlevel*1.1

            maxlevel[update_idx] = max_vals[update_idx] 
            update_idx = min_vals<minlevel*1.1
            minlevel[update_idx] = min_vals[update_idx] 

            update_idx = (min_vals-minlevel)/(maxlevel-minlevel)<0.1
            minlevel[update_idx] =minlevel[update_idx]*0.9+min_vals[update_idx]*0.1

            update_idx = (min_vals-minlevel)/(maxlevel-minlevel)<0.1
            minlevel[update_idx] =minlevel[update_idx]*0.9+min_vals[update_idx]*0.1

        return minlevel,maxlevel
    


    def movmean_buffer(self,timestamp,timestamp_buffer,level_buffer):
        """
        Calculates moving average based on buffered values and timestamps for the input timestamp

        timestamp (float): input timestamp
        timestamp_buffer (np.ndarray): buffered timestamps
        level_buffer (np.ndarray): buffered levels

        return: 
        mm (float): moving average for input timestamp
        """
        timestamps = np.array(timestamp_buffer)
        levels =np.array(level_buffer)
        conf = np.minimum(1,(self.T_conf/2)/(1e-3+abs(timestamp-timestamps)))
        mm = np.average(levels,weights=conf,axis=0)
        return mm

