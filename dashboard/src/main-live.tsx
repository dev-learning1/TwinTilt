import '../styles/base.css';
import '../styles/live.css';
import { LiveOptions } from './domain/LiveOptions';
import { MockTwinSource } from './domain/MockTwinSource';
import { useMujoco } from './hooks/useMujoco';
import { mount } from './mount';
import { LivePage } from './pages/LivePage';
import { MujocoLivePage } from './pages/MujocoLivePage';

const options = new LiveOptions(location.search);

function MujocoApp() {
  return <MujocoLivePage options={options} {...useMujoco()} />;
}

mount(options.source === 'mock' ? <LivePage options={options} source={new MockTwinSource()} /> : <MujocoApp />);
