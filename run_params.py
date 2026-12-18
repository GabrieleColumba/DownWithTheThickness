import glob, os
import data.local_variables as loc


class RunParams:
	'''Metadata of the given run (including the target disk and the run settings).'''

	def __init__(self, wle_um, Texp, config, nsteps=100, nRMS=10, two_comp=False, compact_conf=False, 
	            monosrc=False, replot_only=False, damp=False, cc_dict=None, **analysis_kwargs):
		# Main run parameters (mock obs and fitting)
		self.diskname = 'unassigned'
		self.wle_um = int(wle_um)
		self.wle = wle_um / 1e6		# [m]
		self.Texp = int(Texp)
		self.config = config
		self.sc_name = f'alma.cycle{config}'
		self.cc_name = f'alma.cycle{config[0:2]}.{cc_dict[self.wle]}'
		self.config_list = [self.sc_name, self.cc_name] if compact_conf else [self.sc_name]
		self.config_name = 'concat' if compact_conf else self.sc_name
		self.nsteps = nsteps
		self.nRMS = nRMS
		self.two_comp = two_comp
		self.comp_flag = '2c' if two_comp else '1c'
		self.compact_conf = compact_conf
		self.conf_flag = 'CC' if compact_conf else 'SC'
		self.monosrc = monosrc
		self.xsrc_flag = 'mono' if monosrc else 'xsrc'
		self.replot = replot_only
		self.damp = damp

		self.folder_wle = f'{round(self.wle * 1e3)}mm/'
		self.datadir = loc.data_prefix + self.folder_wle
		self.savedir = (loc.savedir_prefix + self.folder_wle
			+ f'run_{self.Texp}s_{self.comp_flag}_{self.xsrc_flag}_{self.conf_flag}/')

		if not self.replot:
			os.makedirs(self.savedir, exist_ok=True)
		self.targetnames = self.savedir + 'disk*' if self.replot else self.datadir + '*.fits'
		self.disklist = sorted(glob.glob(self.targetnames))
		self.run_name = self.folder_wle[:-1] + f' {self.Texp}s {self.comp_flag} {self.xsrc_flag} {self.conf_flag}'

		# if any analysis kwargs are passed (for sample analysis)
		if analysis_kwargs: 
			self.analistname = analysis_kwargs.get('listname')
			self.analistdir = self.savedir + f'Analysis/{self.analistname}list/'
			[os.makedirs( self.analistdir + f'Figures_{ext}', exist_ok=True ) for ext in ['png', 'pdf']]


	def set_target(self, diskname, fitspath):
		self.diskname = diskname
		self.fitspath = fitspath

	@property
	def disk_N(self):
		'''Get the disk number from the name.'''
		return int(self.diskname.strip('disk_xyz'))

	@property
	def targetpath(self):
		return self.savedir + self.diskname + '/'

	def get_MS_path(self, config_name):
		'''Return the MeasurementSet pathname for a configuration or configuration list.'''
		if type(config_name) == list and len(config_name) > 1:
			MSpath = self.targetpath + f'{self.diskname}.concat.noisy.ms'
		else:
			if type(config_name) == list:
				config_name = config_name[0]
			MSpath = self.targetpath + f'{self.diskname}.{config_name}.noisy.ms'
		return MSpath
